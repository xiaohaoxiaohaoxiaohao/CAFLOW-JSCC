"""DreamSim, LPIPS, DISTS and CLIP for the four-rate reconstruction cache.

Reads the PNGs written by scripts/gen_cbr_recon.py and scores, for every
system and rate:

    dreamsim   learned human-judgement distance, lower is better
    lpips      and dists, recomputed from the same PNGs so that every point in
               the rate-distortion figure comes from one pass and one image set

Source images come from the un-normalised ImageFolder.

Reconstruction FID is not computed here: the PNGs are already the input
fid_compute.py wants, which keeps the Inception pass in one place.

Usage:
    python scripts/eval_cbr_extra_metrics.py --num 500
    python scripts/eval_cbr_extra_metrics.py --num 500 --out results/cbr_extra.csv
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import torch
from PIL import Image
from torchvision import datasets, transforms

ROOT = ROOT
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

CORPORA = {
    'celeba': dict(recon=os.path.join(ROOT, 'results', 'fid_cbr', 'recon'),
                   test=os.path.join(DATA, 'splits/celeba_hq_256/test'),
                   out=os.path.join(ROOT, 'results', 'cbr_extra.csv')),
    'afhq': dict(recon=os.path.join(ROOT, 'results', 'fid_cbr_afhq', 'recon'),
                 test=os.path.join(DATA, 'splits/afhq_256/test'),
                 out=os.path.join(ROOT, 'results', 'cbr_extra_afhq.csv')),
}
RECON = CORPORA['celeba']['recon']
TEST = CORPORA['celeba']['test']
CHUNK = 16
DIRNAME = re.compile(r'(.+)_k(\d+)$')


def load_pngs(d, num):
    files = sorted(f for f in os.listdir(d) if f.endswith('.png'))[:num]
    out = []
    for f in files:
        a = np.asarray(Image.open(os.path.join(d, f)).convert('RGB'),
                       dtype=np.float32) / 255.0
        out.append(torch.from_numpy(a).permute(2, 0, 1))
    return torch.stack(out) if out else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=500)
    ap.add_argument('--snr', type=float, default=10.0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=None,
                    help='default: results/cbr_extra[_<corpus>].csv')
    ap.add_argument('--corpus', default='celeba', choices=sorted(CORPORA))
    ap.add_argument('--test-dir', default=None)
    ap.add_argument('--recon-dir', default=None)
    ap.add_argument('--systems', default=None,
                    help='comma list of systems to score (default: all)')
    args = ap.parse_args()
    dev = args.device
    test_dir = args.test_dir or CORPORA[args.corpus]['test']
    recon_dir = args.recon_dir or CORPORA[args.corpus]['recon']
    out = args.out or CORPORA[args.corpus]['out']

    # ---- source images, un-normalised, same ImageFolder order as the sweep
    src = datasets.ImageFolder(
        root=test_dir, transform=transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(256),
            transforms.ToTensor()]))
    n = min(args.num, len(src))
    X01 = torch.stack([src[i][0] for i in range(n)])          # [N,3,256,256] in [0,1]
    print('source: %d images' % n)

    from dreamsim import dreamsim
    # The package defaults cache_dir to ./models, i.e. relative to the caller's
    # cwd, so the same run would re-download 1.17 GB from GitHub releases
    # depending on where it was launched. Point it at the project cache that
    # already holds the ensemble weights.
    ds_model, _ = dreamsim(pretrained=True, device=dev,
                           cache_dir=os.path.join(ROOT, 'models'))
    ds_model.eval()

    from DISTS_pytorch import DISTS
    from eval_vae import (compute_lpips, compute_psnr, compute_ssim,
                          compute_ms_ssim)
    from compute_metrics import get_clip
    dists_m = DISTS().to(dev).eval()
    clipm = get_clip(dev)

    # DINOv2 ViT-S/14 for a semantic feature-consistency score. The torch.hub
    # checkpoint is already in the local cache, but the hub *code* lives on
    # GitHub, so load the weights into timm's identical architecture instead.
    import timm
    dino = timm.create_model('vit_small_patch14_dinov2.lvd142m',
                             pretrained=False, num_classes=0, img_size=518)
    _ck = os.path.expanduser('~/.cache/torch/hub/checkpoints/'
                             'dinov2_vits14_pretrain.pth')
    dino.load_state_dict(torch.load(_ck, map_location='cpu'), strict=False)
    dino = dino.to(dev).eval()

    _im_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    _im_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def dino_feat(x01):
        # The cached checkpoint fixes the positional grid at 37x37 (518 px),
        # so the input is resized to 518 rather than the usual 224.
        x = torch.nn.functional.interpolate(x01, size=(518, 518),
                                            mode='bicubic', align_corners=False)
        x = (x - _im_mean.to(x.device)) / _im_std.to(x.device)
        return torch.nn.functional.normalize(dino(x), dim=-1)

    dirs = sorted(d for d in os.listdir(recon_dir)
                  if os.path.isdir(os.path.join(recon_dir, d)) and DIRNAME.match(d))
    if args.systems:
        keep = {s.strip() for s in args.systems.split(',')}
        dirs = [d for d in dirs if DIRNAME.match(d).group(1) in keep]
    rows = []
    for name in dirs:
        m = DIRNAME.match(name)
        system, K = m.group(1), int(m.group(2))
        Y = load_pngs(os.path.join(recon_dir, name), n)
        if Y is None or Y.shape[0] < n:
            print('  [skip] %s: %s images' % (name, None if Y is None else Y.shape[0]))
            continue

        ds_v, lp_v, di_v, ps_v, cl_v = [], [], [], [], []
        ss_v, ms_v, dn_v = [], [], []
        with torch.no_grad():
            for s in range(0, n, CHUNK):
                x01 = X01[s:s + CHUNK].to(dev)
                y = Y[s:s + CHUNK].to(dev)
                ds_v.append(float(ds_model(x01, y).mean()))
                lp_v.append(compute_lpips(x01 * 2 - 1, y * 2 - 1))
                di_v.append(float(dists_m(y, x01, batch_average=True)))
                ps_v.append(compute_psnr(x01 * 2 - 1, y * 2 - 1))
                ss_v.append(compute_ssim(x01 * 2 - 1, y * 2 - 1))
                ms_v.append(compute_ms_ssim(x01 * 2 - 1, y * 2 - 1))
                cl_v.append(float((clipm.encode_for_verification(x01 * 2 - 1) *
                                   clipm.encode_for_verification(y * 2 - 1)).sum(-1).mean()))
                dn_v.append(float(dino_feat(x01).mul(dino_feat(y)).sum(-1).mean()))

        rows.append([system, K, K / 65536.0, args.snr,
                     round(float(np.mean(ps_v)), 4),
                     round(float(np.mean(ss_v)), 4),
                     round(float(np.mean(ms_v)), 4),
                     round(float(np.mean(ds_v)), 4),
                     round(float(np.mean(lp_v)), 4),
                     round(float(np.mean(di_v)), 4),
                     round(float(np.mean(cl_v)), 4),
                     round(float(np.mean(dn_v)), 4), n])
        print('%-10s K=%4d  PSNR %.2f  SSIM %.4f  MS-SSIM %.4f  DreamSim %.4f  '
              'LPIPS %.4f  DISTS %.4f  CLIP %.4f  DINOv2 %.4f'
              % (system, K, rows[-1][4], rows[-1][5], rows[-1][6], rows[-1][7],
                 rows[-1][8], rows[-1][9], rows[-1][10], rows[-1][11]), flush=True)

    rows.sort(key=lambda r: (r[1], r[0]))
    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['system', 'K', 'cbr', 'snr_db', 'psnr', 'ssim', 'msssim',
                    'dreamsim', 'lpips', 'dists', 'clip', 'dinov2', 'n_images'])
        w.writerows(rows)
    print('saved ->', out)


if __name__ == '__main__':
    main()

"""Score the two AFHQ SwinJSCC checkpoints on the cross-domain protocol.

Mirrors eval_afhq_full.py's metric set (PSNR, SSIM, MS-SSIM, LPIPS, DISTS,
CLIP, DINOv2) on the same 100 test images, and dumps the reconstructions so
DreamSim and rFID can be added by the dedicated scripts.

Checkpoints are discovered by glob under history/, newest first, so this works
whether the two runs finished this morning or were resumed later.

Usage:
    python scripts/eval_afhq_swin.py --num 100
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
import sys

import numpy as np
import torch
from torchvision import datasets, transforms

ROOT = ROOT
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'baselines/DiffJSCC-main'))

TEST = os.path.join(DATA, 'splits/afhq_256/test')
RECON = os.path.join(ROOT, 'results', 'afhq_recon')
CHUNK = 16


def build_swin(path, model, dev):
    import types
    sys.path.insert(0, os.path.join(ROOT, 'baselines/SwinJSCC-main'))
    from net.network import SwinJSCC
    enc = dict(model=model, img_size=(256, 256), patch_size=2, in_chans=3,
               embed_dims=[96, 128, 192, 256, 320], depths=[2, 2, 2, 2, 2],
               num_heads=[3, 4, 6, 8, 10],
               C=(None if model == 'SwinJSCC_w/_SAandRA' else 2),
               window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
               norm_layer=torch.nn.LayerNorm, patch_norm=True)
    dec = {k: v for k, v in enc.items() if k not in ('patch_size', 'in_chans')}
    dec['embed_dims'] = [320, 256, 192, 128, 96]
    dec['num_heads'] = [10, 8, 6, 4, 3]
    cfg = types.SimpleNamespace(encoder_kwargs=enc, decoder_kwargs=dec, logger=None,
                                pass_channel=True, downsample=5, norm=False,
                                device=dev, CUDA=True)
    a = types.SimpleNamespace(multiple_snr='-5,0,5,10', C='2', model=model,
                              distortion_metric='MSE', trainset='DIV2K',
                              channel_type='awgn', logger=None)
    net = SwinJSCC(a, cfg).to(dev)
    net.load_state_dict(torch.load(path, map_location='cpu'))
    return net.eval()


def newest_checkpoint(pattern):
    hits = sorted(glob.glob(os.path.join(ROOT, 'baselines/SwinJSCC-main/history',
                                         pattern)), key=os.path.getmtime)
    return hits[-1] if hits else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=100)
    ap.add_argument('--snr', type=float, default=10.0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'afhq_swin.csv'))
    args = ap.parse_args()
    dev = args.device

    from eval_vae import compute_psnr, compute_ssim, compute_lpips, compute_ms_ssim
    from compute_metrics import get_clip
    from DISTS_pytorch import DISTS
    from eval_extra_metrics import DINO

    clip = get_clip(dev)
    dsm = DISTS().to(dev).eval()
    dino = DINO(dev)

    # Identify the two AFHQ checkpoints by their parameter names, not by file
    # order: the SA&RA model owns the indexed modulation heads (encoder.bm_list1*,
    # encoder.sm_list1*, 493 tensors) and the w/o model does not (439). Both
    # ship a bare bm_list, so that prefix does not discriminate.
    candidates = sorted(glob.glob(os.path.join(
        ROOT, 'baselines/SwinJSCC-main/history/2026-12-0*/models/*EP80.model')),
        key=os.path.getmtime, reverse=True)
    variants = []
    for ck in candidates:
        sd = torch.load(ck, map_location='cpu')
        has_mod = any('bm_list1' in k for k in sd)
        tag = 'swin_sa' if has_mod else 'swin_nosa'
        model = 'SwinJSCC_w/_SAandRA' if has_mod else 'SwinJSCC_w/o_SAandRA'
        if not any(v[0] == tag for v in variants):
            variants.append((tag, ck, model))
        del sd
    if not variants:
        raise SystemExit('no EP80 checkpoint found')
    print('checkpoints: %s' % [(t, os.path.basename(c)) for t, c, _ in variants], flush=True)

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=t)
    n = min(args.num, len(ds))
    X = torch.stack([ds[i][0] for i in range(n)])
    os.makedirs(RECON, exist_ok=True)

    rows = []
    for tag, ck, model in variants:
        net = build_swin(ck, model, dev)
        outs = []
        with torch.no_grad():
            for s in range(0, n, CHUNK):
                x = X[s:s + CHUNK].to(dev)
                out = net(x, given_SNR=args.snr, given_rate=2)
                y = (out[0] if isinstance(out, tuple) else out).clamp(0, 1)
                outs.append(y.cpu())
        Y = torch.cat(outs, 0)
        np.save(os.path.join(RECON, '%s_snr%+05.1f.npy' % (tag, args.snr)),
                Y.numpy().astype(np.float16))

        acc = {k: [] for k in ('psnr', 'ssim', 'msssim', 'lpips', 'dists', 'clip', 'dino')}
        with torch.no_grad():
            for s in range(0, n, CHUNK):
                x = X[s:s + CHUNK].to(dev)
                x01 = x                      # this loader keeps [0,1]
                x11 = x * 2 - 1              # metrics that expect [-1,1]
                y = Y[s:s + CHUNK].to(dev)
                y11 = y * 2 - 1
                acc['psnr'].append(compute_psnr(x11, y11))
                acc['ssim'].append(compute_ssim(x11, y11))
                acc['msssim'].append(compute_ms_ssim(x11, y11))
                acc['lpips'].append(compute_lpips(x11, y11))
                acc['dists'].append(float(dsm(y, x01, batch_average=True)))
                acc['clip'].append(float((clip.encode_for_verification(x11) *
                                          clip.encode_for_verification(y11)).sum(-1).mean()))
                acc['dino'].append(float((dino.feat(x01) * dino.feat(y)).sum(-1).mean()))
        r = {k: float(np.mean(v)) for k, v in acc.items()}
        rows.append([tag, args.snr] + [round(r[k], 4) for k in
                    ('psnr', 'ssim', 'msssim', 'lpips', 'dists', 'clip', 'dino')])
        print('%-10s PSNR %.2f LPIPS %.4f DISTS %.4f CLIP %.4f DINO %.4f'
              % (tag, r['psnr'], r['lpips'], r['dists'], r['clip'], r['dino']), flush=True)
        del net
        torch.cuda.empty_cache()

    with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['system', 'snr_db', 'psnr', 'ssim', 'msssim', 'lpips', 'dists',
                    'clip', 'dino'])
        w.writerows(rows)
    print('saved ->', args.out)


if __name__ == '__main__':
    main()

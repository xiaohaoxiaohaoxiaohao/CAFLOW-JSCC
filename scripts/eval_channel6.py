"""Six-metric, single-system cross-channel table.

The existing cross-channel sweep (results/channels_200_*.csv) reports four
metrics per row -- PSNR, SSIM, LPIPS, DISTS, CLIP -- for our receiver and a
DeepJSCC baseline. The manuscript's channel table now needs all six metrics the
rest of the paper reports (PSNR, LPIPS, DISTS, CLIP, mIoU, reconstruction FID)
for our receiver alone, because the table is about how the receiver degrades as
the channel changes, not about the size of the gap to a baseline.

Protocol, unchanged from the 200-image pass behind tab:main:

  * 200 held-out CelebA-HQ images, batch size 1, one pass, SNR 10 dB.
  * Power normaliser frozen on the calibration statistics and the transmit
    power pinned, so the per-image protocol is reproduced exactly.
  * Same channel realisations as eval_same_rate_crosschannel.py: y = h z + n,
    receiver equalises z_eq = y / h, E|h|^2 = 1; MIMO uses MRC over Nt*Nr
    branches at a fixed symbol budget.
  * mIoU is SegFormer face-parsing agreement between the source and the
    reconstruction (19 classes), the same parser as the rest of the paper.
  * Reconstruction FID is FID between the reconstructions of one channel and
    the same 200 source images, i.e. a self-reference, so the five rows are
    comparable with each other but not in absolute terms with the 1000-image
    reference behind tab:main.

Reconstructions are dumped as uint8 PNGs, so every number can be recomputed
from them without re-running the model.

Usage:
    python scripts/eval_channel6.py
    python scripts/eval_channel6.py --num 200 --snr 10
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import argparse
import csv
import os
import shutil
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

TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
OURS_STATS = os.path.join(ROOT, 'checkpoints_jscc_stats/power_norm_stats.pt')
LDSC_CKPT = os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt')
LDSC_CFG = os.path.join(ROOT, 'configs/vae_j03_anchor.yaml')
LDSC_JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt')
PARSER = os.path.join(ROOT, 'models_zoo/face-parsing')
OUTDIR = os.path.join(ROOT, 'results', 'channel6')
CHANNELS = [('AWGN', 'awgn'),
            ('Rician ($K=10$)', 'rician'),
            ('SISO Rayleigh', 'rayleigh'),
            ('MIMO $2\\times2$ (MRC)', 'mimo2x2'),
            ('MIMO $4\\times4$ (MRC)', 'mimo4x4')]
CHUNK = 8


def source_images(num):
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                             transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=tf)
    n = min(num, len(ds))
    return torch.stack([ds[i][0] for i in range(n)])


def dump(img01, path):
    a = (img01.permute(1, 2, 0).float().cpu().numpy() * 255 + 0.5).astype(np.uint8)
    Image.fromarray(a).save(path)


@torch.no_grad()
def miou_maps(proc, net, imgs_u8, dev):
    pil = [Image.fromarray(a) for a in imgs_u8]
    inp = proc(images=pil, return_tensors='pt')
    logits = net(**{k: v.to(dev) for k, v in inp.items()}).logits
    up = torch.nn.functional.interpolate(logits, size=pil[0].size[::-1],
                                         mode='bilinear', align_corners=False)
    return up.argmax(1).cpu().numpy()


def miou(a, b, n_cls=19):
    ious = []
    for c in range(n_cls):
        pa, pb = (a == c), (b == c)
        inter = np.logical_and(pa, pb).sum()
        union = np.logical_or(pa, pb).sum()
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--snr', type=float, default=10.0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'channel6.csv'))
    args = ap.parse_args()
    dev = args.device
    os.makedirs(os.path.join(OUTDIR, 'recon'), exist_ok=True)
    os.makedirs(os.path.join(OUTDIR, 'real'), exist_ok=True)

    import yaml
    from eval_vae import VAEEvaluator, compute_psnr
    from compute_metrics import get_clip
    from eval_same_rate_crosschannel import Fading, MIMO

    from transformers import (SegformerImageProcessor,
                              SegformerForSemanticSegmentation)
    proc = SegformerImageProcessor.from_pretrained(PARSER)
    net = SegformerForSemanticSegmentation.from_pretrained(PARSER).to(dev).eval()

    import lpips
    lpm = lpips.LPIPS(net='alex').to(dev).eval()
    from DISTS_pytorch import DISTS
    dsm = DISTS().to(dev).eval()
    clip = get_clip(dev)

    X01 = source_images(args.num)
    X_u8 = [(x.permute(1, 2, 0).numpy() * 255).astype(np.uint8) for x in X01]
    n = len(X_u8)
    print('sources: %d images' % n, flush=True)
    for i, a in enumerate(X_u8):
        Image.fromarray(a).save(os.path.join(OUTDIR, 'real', '%05d.png' % i))
    gt = np.concatenate([miou_maps(proc, net, X_u8[s:s + CHUNK], dev)
                         for s in range(0, n, CHUNK)], 0)
    print('parsed sources', flush=True)

    from power_norm_fix import freeze_power_norm, fix_transmit_power
    ev = VAEEvaluator(LDSC_CKPT,
                      yaml.safe_load(open(LDSC_CFG, encoding='utf-8')),
                      device=dev, joint_ckpt=LDSC_JOINT)
    freeze_power_norm(ev.jscc, OURS_STATS, verbose=True)
    ps = fix_transmit_power(ev.jscc, verbose=True)
    ev.jscc.eval(); ev.vae.vae.eval(); ev.model.eval()

    rows = []
    for label, key in CHANNELS:
        if key in ('awgn', 'rician', 'rayleigh'):
            ev.jscc.jscc.channel = Fading(key, power=ps).to(dev)
        else:
            m = 2 if key == 'mimo2x2' else 4
            ev.jscc.jscc.channel = MIMO(m, m, power=ps).to(dev)

        ddir = os.path.join(OUTDIR, 'recon', key)
        if os.path.isdir(ddir):
            shutil.rmtree(ddir)
        os.makedirs(ddir)

        psnr_l, lp_l, ds_l, cl_l = [], [], [], []
        rec_u8 = []
        with torch.no_grad():
            for i in range(n):
                x01 = X01[i:i + 1].to(dev)
                s = torch.full((1,), args.snr, device=dev)
                x11 = x01 * 2 - 1
                z0 = ev.vae.encode(x11)
                zh = ev.jscc(z0, s)
                zr = ev.reconstruct_latent(zh, s, steps=1)
                y01 = (ev.vae.decode(zr).clamp(-1, 1) + 1) / 2

                a11, b11 = x11, y01 * 2 - 1
                psnr_l.append(compute_psnr(a11, b11))
                lp_l.append(float(lpm(a11, b11).mean()))
                ds_l.append(float(dsm(x01, y01, batch_average=True)))
                cl_l.append(float((clip.encode_for_verification(a11) *
                                   clip.encode_for_verification(b11)).sum(-1).mean()))

                u8 = ((y01[0].permute(1, 2, 0).float().cpu().numpy() * 255 + 0.5)
                      .astype(np.uint8))
                rec_u8.append(u8)
                Image.fromarray(u8).save(os.path.join(ddir, '%05d.png' % i))
                if (i + 1) % 25 == 0:
                    print('  %-7s %d/%d' % (key, i + 1, n), flush=True)

        rm = np.concatenate([miou_maps(proc, net, rec_u8[s:s + CHUNK], dev)
                             for s in range(0, n, CHUNK)], 0)
        mi = float(np.mean([miou(g, r) for g, r in zip(gt, rm)]))
        row = dict(channel=label, key=key, psnr=float(np.mean(psnr_l)),
                   lpips=float(np.mean(lp_l)), dists=float(np.mean(ds_l)),
                   clip=float(np.mean(cl_l)), miou=mi)
        rows.append(row)
        print('%-9s PSNR=%.2f LPIPS=%.3f DISTS=%.3f CLIP=%.3f mIoU=%.3f'
              % (key, row['psnr'], row['lpips'], row['dists'], row['clip'],
                 row['miou']), flush=True)

    # ---- reconstruction FID, self-referenced on the same 200 sources
    from torchmetrics.image.fid import FrechetInceptionDistance

    def load(d):
        fs = sorted(f for f in os.listdir(d) if f.endswith('.png'))
        arr = [torch.from_numpy(np.asarray(Image.open(os.path.join(d, f)).convert('RGB'),
                                           dtype=np.float32) / 255.0).permute(2, 0, 1)
               for f in fs]
        return torch.stack(arr).to(dev)

    real = load(os.path.join(OUTDIR, 'real'))

    def feed(metric, imgs, is_real):
        with torch.no_grad():
            for i in range(0, imgs.shape[0], 32):
                metric.update(imgs[i:i + 32], real=is_real)

    for row in rows:
        fake = load(os.path.join(OUTDIR, 'recon', row['key']))
        fm = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
        feed(fm, real, True)
        feed(fm, fake, False)
        with torch.no_grad():
            row['rfid'] = float(fm.compute())
        del fm
        torch.cuda.empty_cache()
        print('%-9s rFID=%.1f' % (row['key'], row['rfid']), flush=True)

    cols = ['channel', 'key', 'psnr', 'lpips', 'dists', 'clip', 'miou', 'rfid']
    with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r['channel'], r['key']] + ['%.4f' % r[c] for c in cols[2:]])
    print('\nsaved -> %s' % args.out)


if __name__ == '__main__':
    main()

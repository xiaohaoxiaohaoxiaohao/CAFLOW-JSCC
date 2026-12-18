"""Where else is there headroom of the same kind as the refiner's alpha?

The alpha fix worked because the delivered refiner was MISCALIBRATED, not
undertrained: a single scalar, fitted on the training split, bought 0.18 dB
with no perceptual cost. The question here is whether other stages carry the
same kind of defect -- something cheap and post-hoc, not a retrain.

Three candidates, each a closed-form fit with no optimisation:

  1. per-channel affine on the received latent before decoding
         z' = a_c * z_hat + b_c          (a_c, b_c fitted per latent channel)
     The adapted decoder was fitted on noise-augmented CLEAN latents; the
     received ẑ has never had exactly that distribution, and a per-channel
     gain/bias is the cheapest possible correction.

  2. per-channel affine on the refiner output
         z' = a_c * z_rec + b_c

  3. the same, but restricted to a global gain (which is the alpha fix).

All three are fitted on the TRAIN split by least squares and scored on TEST.
If the affine gain over the global scalar is ~0, the remaining headroom is in
the network, not in calibration, and no post-hoc fix will find it.

Usage:
    python scripts/probe_posthoc_calibration.py --num 120
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os
import numpy as np
import torch
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
from eval_vae import (VAEEvaluator, compute_psnr, compute_lpips,     # noqa: E402
                      snr_to_anchor_time)

CKPT = os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt')
CFG = os.path.join(ROOT, 'configs/vae_j03_anchor.yaml')
JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt')
SPLITS = {'train': os.path.join(DATA, 'splits/celeba_hq_256/train'),
          'test': os.path.join(DATA, 'splits/celeba_hq_256/test')}
SNR = 10.0


def load(split, n, bs=20):
    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=SPLITS[split], transform=t)
    return DataLoader(torch.utils.data.Subset(ds, range(n)), batch_size=bs,
                      shuffle=False, num_workers=2)


@torch.no_grad()
def collect(ev, dl, device):
    """Per-image latents and pixels, fixed channel realisation."""
    out = {'z0': [], 'zh': [], 'zr': [], 'x': []}
    for x, _ in dl:
        x = x.to(device)
        z0 = ev.vae.encode(x)
        zh = ev.jscc(z0, torch.full((x.shape[0],), SNR, device=device))
        ta = float(snr_to_anchor_time(SNR, ev.anchor_sigma_c2,
                                      ev.anchor_signal_power))
        ti = ev._t_index(torch.full((x.shape[0],), ta, device=device),
                         x.shape[0], device)
        v = ev.model(zh, ti, snr_db=SNR, z_cond=zh)
        out['z0'].append(z0.cpu()); out['zh'].append(zh.cpu())
        out['zr'].append((zh + (1.0 - ta) * v).cpu()); out['x'].append(x.cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def fit_affine(src, tgt):
    """Per-channel least squares  tgt ~ a*src + b  (shared across pixels)."""
    a = torch.zeros(1, src.shape[1], 1, 1)
    b = torch.zeros(1, src.shape[1], 1, 1)
    for c in range(src.shape[1]):
        s = src[:, c].reshape(-1); t = tgt[:, c].reshape(-1)
        s = s.double(); t = t.double()
        A = torch.stack([s, torch.ones_like(s)], 1)
        sol = torch.linalg.lstsq(A, t.unsqueeze(1)).solution
        a[0, c, 0, 0] = sol[0, 0].float(); b[0, c, 0, 0] = sol[1, 0].float()
    return a, b


def eval_variant(ev, d, kind, a=None, b=None, device='cuda:0', scale=1.0):
    x = d['x'].to(device)
    if kind == 'rec':
        z = d['zr'].to(device)
        v, _ = ev.jscc(torch.empty(0, 4, 32, 32, device=device), device) \
            if False else (None, None)
    else:
        z = d['zh'].to(device)
    if a is not None:
        z = a.to(device) * z + b.to(device)
    if kind == 'rec_scale':
        ta = float(snr_to_anchor_time(SNR, ev.anchor_sigma_c2,
                                      ev.anchor_signal_power))
        z = d['zh'].to(device) + scale * (d['zr'].to(device) - d['zh'].to(device))
    y = ev.vae.decode(z.clamp(-6, 6))
    return float(compute_psnr(x, y)), float(compute_lpips(x, y))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=120)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    ev = VAEEvaluator(CKPT, yaml.safe_load(open(CFG, encoding='utf-8')),
                      device=args.device, joint_ckpt=JOINT)
    dtr = collect(ev, load('train', args.num), args.device)
    dte = collect(ev, load('test', args.num), args.device)

    print('\nper-channel statistics at %.0f dB' % SNR)
    print('%6s %10s %10s %10s' % ('chan', 'z0 std', 'zhat std', 'zrec std'))
    for c in range(4):
        print('%6d %10.3f %10.3f %10.3f' % (c, dtr['z0'][:, c].std(),
                                            dtr['zh'][:, c].std(),
                                            dtr['zr'][:, c].std()))

    a_h, b_h = fit_affine(dtr['zh'], dtr['z0'])
    a_r, b_r = fit_affine(dtr['zr'], dtr['z0'])
    print('\nfitted affine (train) on z_hat : a=%s b=%s'
          % (np.round(a_h.flatten().numpy(), 3), np.round(b_h.flatten().numpy(), 3)))
    print('fitted affine (train) on z_rec : a=%s b=%s'
          % (np.round(a_r.flatten().numpy(), 3), np.round(b_r.flatten().numpy(), 3)))

    print('\n%-28s %8s %8s' % ('variant (TEST)', 'PSNR', 'LPIPS'))
    rows = [
        ('z_hat  (no refiner)', 'hat', None, None),
        ('z_rec  (as reported)', 'rec', None, None),
        ('z_hat  + per-chan affine', 'hat', a_h, b_h),
        ('z_rec  + per-chan affine', 'rec', a_r, b_r),
    ]
    for name, kind, a, b in rows:
        p, l = eval_variant(ev, dte, kind, a, b, args.device)
        print('%-28s %8.3f %8.4f' % (name, p, l))
    for s in (0.5, 0.65):
        p, l = eval_variant(ev, dte, 'rec_scale', None, None, args.device, s)
        print('%-28s %8.3f %8.4f' % ('z_rec  + global scale %.2f' % s, p, l))


if __name__ == '__main__':
    main()

"""Estimate the transmitter's per-symbol normalisation statistics.

The SwinJSCC encoder normalises its 128 output symbols with a BatchNorm that
has `track_running_stats=False`, so at inference it uses the statistics of
whatever batch it is handed. This script computes the population statistics
from the training split and saves them, after which the transmitter is a
per-image function (see src/power_norm_fix.py for the measurements).

The calibration set is the *training* split, never the test split: the
statistics are part of the transmitter, and a transmitter fitted on test images
would be a leak.

Usage:
    python scripts/calibrate_power_norm.py --num 2000 --snr 10
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, argparse
import torch
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
from eval_vae import VAEEvaluator                             # noqa: E402
from power_norm_fix import _find_power_norm, DEFAULT_STATS     # noqa: E402

TRAIN = os.path.join(DATA, 'splits/celeba_hq_256/train')
CKPT = os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt')
CFG = os.path.join(ROOT, 'configs/vae_j03_anchor.yaml')
JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--snr', type=float, default=10.0,
                    help='the transmitter is SNR-independent up to power_norm, so '
                         'any value gives the same statistics; 10 dB is the '
                         'operating point')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=DEFAULT_STATS)
    ap.add_argument('--ckpt', default=CKPT, help='JSCC+DiT checkpoint')
    ap.add_argument('--config', default=CFG)
    ap.add_argument('--joint', default=JOINT)
    ap.add_argument('--train-dir', default=TRAIN)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding='utf-8'))
    ev = VAEEvaluator(args.ckpt, cfg, device=args.device, joint_ckpt=args.joint)

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=args.train_dir, transform=t)
    dl = DataLoader(torch.utils.data.Subset(ds, range(args.num)),
                    batch_size=args.batch, shuffle=False, num_workers=0)

    pn = _find_power_norm(ev.jscc)
    seen = []
    h = pn.register_forward_hook(lambda m, i, o: seen.append(i[0].detach()))
    n = 0
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(args.device)
            ev.jscc(ev.vae.encode(x), torch.full((x.shape[0],), args.snr, device=args.device))
            n += x.shape[0]
            if n % 400 < args.batch:
                print('  %d/%d' % (min(n, args.num), args.num), flush=True)
    h.remove()

    Z = torch.cat(seen, 0)
    mu = Z.mean(0)
    var = Z.var(0, unbiased=False)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({'mean': mu.cpu(), 'var': var.cpu(), 'n': int(Z.shape[0]),
                'snr_db': args.snr, 'calibration_split': TRAIN}, args.out)
    print('\ncollected %s   mean in [%.3f, %.3f]   sd in [%.3f, %.3f]'
          % (tuple(Z.shape), mu.min(), mu.max(), var.sqrt().min(), var.sqrt().max()))
    print('saved -> %s' % args.out)


if __name__ == '__main__':
    main()

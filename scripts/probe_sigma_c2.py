"""Measure the two-source error model of Section III-D for a given checkpoint.

sigma_c^2 is the variance of the codec's noiseless round-trip error; sigma_n^2
is the seed-differencing estimate of the channel contribution at a stated SNR.
Both are per-latent-element and are what the compression-aware anchor of
Eq. (anchor) is parameterised by, so a front end trained for a new domain needs
its own pair before it is trained.

Reported alongside is the mean symbol power, which the anchor also needs.

Usage:
    python scripts/probe_sigma_c2.py --ckpt checkpoints_vae_div2k/model_vae_050000.pt \
        --config configs/vae_j03_anchor.yaml --data $LDSC_DATA/splits/celeba_hq_256/test \
        --num 256 --seeds 8 --snr 10
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, json, argparse
import numpy as np
import torch
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
from eval_vae import VAEEvaluator                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--num', type=int, default=256)
    ap.add_argument('--seeds', type=int, default=8)
    ap.add_argument('--snr', type=float, default=10.0)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding='utf-8'))
    ev = VAEEvaluator(args.ckpt, cfg, device=args.device)
    ev.jscc.eval(); ev.vae.vae.eval()

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=args.data, transform=t)
    dl = DataLoader(torch.utils.data.Subset(ds, range(args.num)), batch_size=8,
                    shuffle=False, num_workers=0)

    # captured signal power, before the channel adds noise
    powers = []
    pn = None
    for m in ev.jscc.modules():
        if m.__class__.__name__ == 'BatchNorm1d' and getattr(m, 'num_features', 0) == cfg['channel_uses']:
            pn = m
            break
    if pn is not None:
        pn.register_forward_hook(lambda m, i, o: powers.append(o.detach().pow(2).mean().item()))

    z0s, c_terms = [], []
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(args.device)
            z0 = ev.vae.encode(x)
            zh = ev.jscc(z0, torch.full((x.shape[0],), args.snr, device=args.device))
            z0s.append(z0.cpu()); c_terms.append((zh - z0).cpu())
    Z0 = torch.cat(z0s, 0)
    d = Z0[0].numel()
    sigma_c2 = float((torch.cat(c_terms, 0).double() ** 2).sum() / (len(Z0) * d))

    # seed differencing at a fixed SNR
    zs = []
    for s in range(args.seeds):
        torch.manual_seed(1000 + s); torch.cuda.manual_seed_all(1000 + s)
        out = []
        with torch.no_grad():
            for x, _ in dl:
                x = x.to(args.device)
                zh = ev.jscc(ev.vae.encode(x), torch.full((x.shape[0],), args.snr, device=args.device))
                out.append(zh.cpu())
        zs.append(torch.cat(out, 0))
    Z = torch.stack(zs, 0).double()             # [S, N, 4, 32, 32]
    mean = Z.mean(0)
    sigma_n2 = float(((Z - mean) ** 2).sum() / (args.seeds * Z.shape[1] * d))

    eta = sigma_n2 / (sigma_c2 + sigma_n2)
    Ps = float(np.mean(powers)) if powers else float('nan')
    print('N=%d  seeds=%d  SNR=%.1f dB' % (len(Z0), args.seeds, args.snr))
    print('  sigma_c2 = %.4f' % sigma_c2)
    print('  sigma_n2 = %.4f' % sigma_n2)
    print('  ratio    = %.1f' % (sigma_c2 / sigma_n2))
    print('  eta      = %.3f' % eta)
    print('  mean symbol power = %.4f' % Ps)
    if args.out:
        json.dump({'sigma_c2': sigma_c2, 'sigma_n2': sigma_n2, 'eta': eta,
                   'signal_power': Ps, 'snr': args.snr, 'n': len(Z0), 'seeds': args.seeds},
                  open(args.out, 'w'), indent=2)
        print('saved ->', args.out)


if __name__ == '__main__':
    main()

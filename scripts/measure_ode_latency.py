"""Receiver latency against the number of Euler steps (Table VII).

Times the same span Table IV times -- VAE encode, SwinJSCC, the anchor-to-t=1
integration, VAE decode -- one image at a time on the GPU with a synchronisation
on either side of the forward, so N=1 reproduces the 22.6 ms entry.

Usage:
    python scripts/measure_ode_latency.py
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import csv
import os
import sys
import time

import torch
import yaml

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_vae import VAEEvaluator                                        # noqa
from power_norm_fix import freeze_power_norm, fix_transmit_power         # noqa

CKPT = os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt')
CFG = os.path.join(ROOT, 'configs/vae_j03_anchor.yaml')
JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt')
STATS = os.path.join(ROOT, 'checkpoints_jscc_stats/power_norm_stats.pt')
OUT = os.path.join(ROOT, 'results', 'tccn_a2_latency.csv')
STEPS = (1, 2, 5, 10, 20)
SNR = 10.0
WARM, REPS = 5, 30


def main():
    dev = 'cuda:0'
    ev = VAEEvaluator(CKPT, yaml.safe_load(open(CFG, encoding='utf-8')),
                      device=dev, joint_ckpt=JOINT)
    freeze_power_norm(ev.jscc, STATS, verbose=False)
    fix_transmit_power(ev.jscc, verbose=False)
    ev.jscc.eval(); ev.vae.vae.eval(); ev.model.eval()
    # The evaluator defaults to Heun, which spends two DiT evaluations per
    # step; the table counts Euler steps, so pin the integrator here too.
    ev.ode_method = 'euler'

    torch.manual_seed(0)
    x = torch.rand(1, 3, 256, 256, device=dev) * 2 - 1
    snr = torch.full((1,), SNR, device=dev)

    rows = []
    for n in STEPS:
        with torch.no_grad():
            for _ in range(WARM):
                z0 = ev.vae.encode(x)
                zh = ev.jscc(z0, snr)
                ev.vae.decode(ev.reconstruct_latent(zh, SNR, steps=n))
            torch.cuda.synchronize()
            ts = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                z0 = ev.vae.encode(x)
                zh = ev.jscc(z0, snr)
                zr = ev.reconstruct_latent(zh, SNR, steps=n)
                ev.vae.decode(zr)
                torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
        ms = sorted(ts)
        med = ms[len(ms) // 2]
        mean = sum(ts) / len(ts)
        rows.append((n, round(mean, 2), round(med, 2), round(ms[0], 2), round(ms[-1], 2)))
        print('N=%2d  mean %.2f ms  median %.2f  min %.2f  max %.2f'
              % rows[-1], flush=True)

    with open(OUT, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['steps', 'ms_mean', 'ms_median', 'ms_min', 'ms_max'])
        w.writerows(rows)
    print('saved ->', OUT)


if __name__ == '__main__':
    main()

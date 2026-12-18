"""Per-component receiver latency at rho=1/3072 (Table IV / Sec. VI-E).

Times each span of the receiver path separately under the same protocol as
measure_ode_latency.py (one image, 5 warmup + 30 reps, a synchronisation on
either side of every forward), so the components are individually measured
rather than inferred from the total:

    VAE encode | SwinJSCC | anchor lookup + one Euler DiT step | VAE decode

also reports the full N=1 path and the N=1 -> N=2 increment, which is the
marginal cost of one extra DiT evaluation.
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
OUT = os.path.join(ROOT, 'results', 'tccn_a2_components.csv')
SNR = 10.0
WARM, REPS = 5, 30


def bench(fn):
    torch.cuda.synchronize()
    for _ in range(WARM):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return sum(ts) / len(ts), ts[len(ts) // 2]


def main():
    dev = 'cuda:0'
    ev = VAEEvaluator(CKPT, yaml.safe_load(open(CFG, encoding='utf-8')),
                      device=dev, joint_ckpt=JOINT)
    freeze_power_norm(ev.jscc, STATS, verbose=False)
    fix_transmit_power(ev.jscc, verbose=False)
    ev.jscc.eval(); ev.vae.vae.eval(); ev.model.eval()
    ev.ode_method = 'euler'

    torch.manual_seed(0)
    x = torch.rand(1, 3, 256, 256, device=dev) * 2 - 1
    snr = torch.full((1,), SNR, device=dev)

    with torch.no_grad():
        z0 = ev.vae.encode(x)
        zh = ev.jscc(z0, snr)
        z1 = ev.reconstruct_latent(zh, SNR, steps=1)
        z2 = ev.reconstruct_latent(zh, SNR, steps=2)

    parts = [
        ('vae_encode', lambda: ev.vae.encode(x)),
        ('swinjscc', lambda: ev.jscc(z0, snr)),
        ('reconstruct_n1', lambda: ev.reconstruct_latent(zh, SNR, steps=1)),
        ('reconstruct_n2', lambda: ev.reconstruct_latent(zh, SNR, steps=2)),
        ('vae_decode', lambda: ev.vae.decode(z1)),
        ('full_n1', lambda: ev.vae.decode(ev.reconstruct_latent(
            ev.jscc(ev.vae.encode(x), snr), SNR, steps=1))),
    ]

    rows = []
    with torch.no_grad():
        for name, fn in parts:
            mean, med = bench(fn)
            rows.append((name, round(mean, 2), round(med, 2)))
            print('%-16s mean %.2f ms  median %.2f' % rows[-1], flush=True)

    with open(OUT, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['component', 'ms_mean', 'ms_median'])
        w.writerows(rows)
    print('saved ->', OUT)


if __name__ == '__main__':
    main()

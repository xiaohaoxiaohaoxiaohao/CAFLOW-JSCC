"""Reconstruction FID on AFHQ from the cached reconstructions.

The DIV2K cross-domain table carries rFID computed over its 100 validation
crops, so the AFHQ table needs the same quantity to be readable side by side.
Both reference and reconstruction sets have 100 images, which makes the
estimate noisy -- the table note says so.

Usage:
    python scripts/eval_afhq_rfid.py --num 100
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
sys.path.insert(0, os.path.join(ROOT, 'src'))

RECON = os.path.join(ROOT, 'results', 'afhq_recon')
TEST = os.path.join(DATA, 'splits/afhq_256/test')
CHUNK = 32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=100)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'afhq_rfid.csv'))
    args = ap.parse_args()
    dev = args.device

    from torchmetrics.image.fid import FrechetInceptionDistance

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=t)
    n = min(args.num, len(ds))
    real = torch.stack([ds[i][0] for i in range(n)]).to(dev)

    def feed(metric, imgs, is_real):
        with torch.no_grad():
            for s in range(0, imgs.shape[0], CHUNK):
                metric.update(imgs[s:s + CHUNK], real=is_real)

    files = sorted(glob.glob(os.path.join(RECON, '*.npy')))
    rows = []
    for f in files:
        Y = torch.from_numpy(np.load(f)).float()
        if Y.shape[0] < n:
            print('  [skip] %s: %d images' % (os.path.basename(f), Y.shape[0]))
            continue
        Y = Y[:n].to(dev)
        m = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)
        feed(m, real, True)
        feed(m, Y, False)
        with torch.no_grad():
            val = float(m.compute())
        name = os.path.basename(f)[:-4]
        system, snr = name.rsplit('_snr', 1)
        rows.append([system, float(snr), round(val, 2), n])
        print('%-14s SNR %+5.1f  rFID %8.2f' % (system, float(snr), val), flush=True)
        del m
        torch.cuda.empty_cache()

    rows.sort(key=lambda r: (r[0], r[1]))
    with open(args.out, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['system', 'snr_db', 'rfid', 'n_images'])
        w.writerows(rows)
    print('saved ->', args.out)


if __name__ == '__main__':
    main()

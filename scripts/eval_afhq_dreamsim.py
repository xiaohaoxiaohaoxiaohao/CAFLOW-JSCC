"""DreamSim for the AFHQ pass, in a process that never imports DiffJSCC.

DreamSim's DINO backbone does `from utils import trunc_normal_`. The DiffJSCC
baseline ships a directory named `utils`, which Python binds as a namespace
package and which then shadows the backbone's module -- the import fails no
matter what order sys.path is built in, because the binding happens when
DiffJSCC is first imported. Keeping this script free of every baseline import
avoids the collision entirely; it reads the reconstructions that
scripts/eval_afhq_full.py dumps.

Usage:
    python scripts/eval_afhq_dreamsim.py --num 100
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

RECON = os.path.join(ROOT, 'results', 'afhq_recon')
TEST = os.path.join(DATA, 'splits/afhq_256/test')
CHUNK = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=100)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'afhq_dreamsim.csv'))
    args = ap.parse_args()
    dev = args.device

    from dreamsim import dreamsim
    model, _ = dreamsim(pretrained=True, device=dev)
    model.eval()

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=t)
    n = min(args.num, len(ds))
    X = torch.stack([ds[i][0] for i in range(n)])

    files = sorted(glob.glob(os.path.join(RECON, '*.npy')))
    rows = []
    for f in files:
        Y = torch.from_numpy(np.load(f)).float()
        if Y.shape[0] < n:
            print('  [skip] %s: %d images' % (os.path.basename(f), Y.shape[0]))
            continue
        vals = []
        with torch.no_grad():
            for s in range(0, n, CHUNK):
                vals.append(float(model(X[s:s + CHUNK].to(dev),
                                        Y[s:s + CHUNK].to(dev)).mean()))
        name = os.path.basename(f)[:-4]
        system, snr = name.rsplit('_snr', 1)
        rows.append([system, float(snr), round(float(np.mean(vals)), 4), n])
        print('%-14s SNR %+5.1f  DreamSim %.4f' % (system, float(snr), rows[-1][2]),
              flush=True)

    rows.sort(key=lambda r: (r[0], r[1]))
    with open(args.out, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['system', 'snr_db', 'dreamsim', 'n_images'])
        w.writerows(rows)
    print('saved ->', args.out)


if __name__ == '__main__':
    main()

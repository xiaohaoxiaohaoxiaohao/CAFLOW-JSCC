"""DreamSim for a CDDM reconstruction directory (Fig. 4, DreamSim panel).

The six-metric scorer (eval_cddm_six.py) predates the DreamSim panel and does
not compute it; this script closes that gap for one SNR at a time, using the
same convention as results/celeba_extra.csv: DreamSim on [0,1] tensors with the
order (source, reconstruction), 200 held-out CelebA-HQ images.

Usage:
    python scripts/eval_cddm_dreamsim.py --recon-dir DIR --out CSV
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import argparse
import csv
import os

import numpy as np
import torch
from PIL import Image
from torchvision import datasets, transforms

ROOT = ROOT
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache'))
TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
DEV = 'cuda:0'
CHUNK = 16


def load_rec(recon_dir):
    fs = sorted(f for f in os.listdir(recon_dir) if f.endswith('.png'))
    arr = [torch.from_numpy(np.asarray(Image.open(os.path.join(recon_dir, f))
                                       .convert('RGB'), dtype=np.float32) / 255.0
                            ).permute(2, 0, 1) for f in fs]
    return torch.stack(arr)


def source_images(num):
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                             transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=tf)
    n = min(num, len(ds))
    return torch.stack([ds[i][0] for i in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--recon-dir', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    y01 = load_rec(args.recon_dir)
    x01 = source_images(y01.shape[0])
    n = y01.shape[0]
    print('DreamSim over %d reconstructions' % n, flush=True)

    from dreamsim import dreamsim
    model, _ = dreamsim(pretrained=True, device=DEV)
    model.eval()

    vals = []
    with torch.no_grad():
        for s in range(0, n, CHUNK):
            vals.append(float(model(x01[s:s + CHUNK].to(DEV),
                                    y01[s:s + CHUNK].to(DEV)).mean()))
    ds = float(np.mean(vals))
    print('DreamSim %.4f' % ds, flush=True)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['dreamsim', 'n'])
        w.writerow([round(ds, 4), n])
    print('saved ->', args.out)


if __name__ == '__main__':
    main()

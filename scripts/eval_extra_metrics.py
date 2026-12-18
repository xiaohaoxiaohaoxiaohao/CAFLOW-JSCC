import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
"""Extra perceptual / semantic metrics computed from cached reconstructions.

The main sweep (scripts/eval_celeba_full.py) writes every reconstruction it
generates to results/recon_celeba/<snr>_<system>.npy. That cache exists so a
metric can be added later without paying for another generation pass -- which
matters because DiffJSCC alone costs ~35 min per SNR.

This script adds the three metrics the main pass does not carry:

    dreamsim   learned human-judgement distance (ensemble: DINO + CLIP),
               lower is better. Inputs are [0,1]; the model resizes to 224.
    dino_cos   DINOv2 ViT-S/14 CLS cosine to the source, higher is better.
               This is the "DINO score" reported by diffusion papers.
    dists      structural-texture similarity, lower is better. Included here
               as well so one table holds all three.

Usage:
    python scripts/eval_extra_metrics.py
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

CACHE = os.path.join(ROOT, 'results', 'recon_celeba')
TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
DINO_REPO = 'C:/Users/admin/.cache/torch/hub/facebookresearch_dinov2_main'
CHUNK = 16
NAME = re.compile(r'snr([+-]?\d+\.\d+)_(.+)\.npy')


class DINO:
    def __init__(self, dev):
        self.m = torch.hub.load(DINO_REPO, 'dinov2_vits14', source='local',
                                pretrained=True).to(dev).eval()
        for p in self.m.parameters():
            p.requires_grad = False
        self.dev = dev
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def feat(self, x01):
        x = x01.to(self.dev)
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False)
        return F.normalize(self.m((x.clamp(0, 1) - self.mean) / self.std), p=2, dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'celeba_extra.csv'))
    args = ap.parse_args()
    dev = args.device

    files = sorted(glob.glob(os.path.join(CACHE, '*.npy')))
    if not files:
        print('no cached reconstructions in %s' % CACHE)
        return 1
    print('found %d cached reconstruction files' % len(files))

    from DISTS_pytorch import DISTS
    from dreamsim import dreamsim
    dsm = DISTS().to(dev).eval()
    ds_model, _ = dreamsim(pretrained=True, device=dev)
    ds_model.eval()
    dino = DINO(dev)

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=TEST, transform=t)
    idx = list(range(args.num))

    rows = []
    for f in files:
        m = NAME.match(os.path.basename(f))
        if not m:
            continue
        snr, system = float(m.group(1)), m.group(2)
        Y = torch.from_numpy(np.load(f)).float()          # [N,3,256,256] in [0,1]
        if Y.shape[0] < len(idx):
            print('  [skip] %s: only %d images' % (os.path.basename(f), Y.shape[0]))
            continue
        X = torch.stack([ds[i][0] for i in idx])          # [N,3,256,256] in [-1,1]
        X01 = (X + 1) / 2

        ds_v, dino_v, dists_v = [], [], []
        with torch.no_grad():
            for s in range(0, len(idx), CHUNK):
                x = X[s:s + CHUNK].to(dev)
                x01 = (x + 1) / 2
                y = Y[s:s + CHUNK].to(dev)
                ds_v.append(float(ds_model(x01, y).mean()))
                dino_v.append(float((dino.feat(x01) * dino.feat(y)).sum(-1).mean()))
                dists_v.append(float(dsm(y, x01, batch_average=True)))
        rows.append([system, snr, round(float(np.mean(ds_v)), 4),
                     round(float(np.mean(dino_v)), 4), round(float(np.mean(dists_v)), 4)])
        print('%-13s SNR %+5.1f  DreamSim %.4f  DINO %.4f  DISTS %.4f'
              % (system, snr, rows[-1][2], rows[-1][3], rows[-1][4]), flush=True)

    rows.sort(key=lambda r: (r[0], r[1]))
    with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['system', 'snr_db', 'dreamsim', 'dino_cos', 'dists'])
        w.writerows(rows)
    print('saved ->', args.out)
    return 0


if __name__ == '__main__':
    sys.exit(main())

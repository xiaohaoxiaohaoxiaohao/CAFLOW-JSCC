"""Six-metric row for the CDDM baseline from its dumped reconstructions.

Reads the PNGs written by eval_JSCC_with_CDDM (run_1_3072/recon/%05d.png) and
scores them against the same 200 held-out sources the paper uses, with the
metric conventions of scripts/eval_channel6.py:
  PSNR / CLIP on [-1,1], DISTS on [0,1], LPIPS(alex) on [-1,1],
  mIoU vs SegFormer face parsing of the source, rFID with
  FrechetInceptionDistance(feature=2048, normalize=True) on float [0,1].
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import csv
import os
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

RUN = os.path.join(ROOT, 'baselines/cddm/run_1_3072')
TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
PARSER = os.path.join(ROOT, 'models_zoo/face-parsing')
REC = os.path.join(RUN, 'recon')
OUT = os.path.join(RUN, 'cddm_row.csv')
DEV = 'cuda:0'
CHUNK = 8


def load_rec():
    fs = sorted(f for f in os.listdir(REC) if f.endswith('.png'))
    arr = [torch.from_numpy(np.asarray(Image.open(os.path.join(REC, f))
                                       .convert('RGB'), dtype=np.float32) / 255.0
                            ).permute(2, 0, 1) for f in fs]
    return torch.stack(arr)

def source_images(num):
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                             transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=tf)
    n = min(num, len(ds))
    return torch.stack([ds[i][0] for i in range(n)])


def miou_maps(proc, net, imgs_u8):
    pil = [Image.fromarray(a) for a in imgs_u8]
    inp = proc(images=pil, return_tensors='pt')
    logits = net(**{k: v.to(DEV) for k, v in inp.items()}).logits
    up = torch.nn.functional.interpolate(logits, size=pil[0].size[::-1],
                                         mode='bilinear', align_corners=False)
    return up.argmax(1).cpu().numpy()


def miou(a, b, n_cls=19):
    ious = []
    for c in range(n_cls):
        pa, pb = (a == c), (b == c)
        union = np.logical_or(pa, pb).sum()
        if union > 0:
            ious.append(np.logical_and(pa, pb).sum() / union)
    return float(np.mean(ious)) if ious else 1.0


def main():
    global REC, OUT
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--recon-dir', default=REC,
                    help='directory of the CDDM reconstructions to score')
    ap.add_argument('--out', default=OUT,
                    help='CSV the six-metric row is written to')
    args = ap.parse_args()
    REC, OUT = args.recon_dir, args.out

    y01 = load_rec()
    n = y01.shape[0]
    x01 = source_images(n)
    print('scoring %d reconstructions' % n, flush=True)

    from eval_vae import compute_psnr
    from compute_metrics import get_clip
    from transformers import (SegformerImageProcessor,
                              SegformerForSemanticSegmentation)
    import lpips
    from DISTS_pytorch import DISTS

    proc = SegformerImageProcessor.from_pretrained(PARSER)
    seg = SegformerForSemanticSegmentation.from_pretrained(PARSER).to(DEV).eval()
    lpm = lpips.LPIPS(net='alex').to(DEV).eval()
    dsm = DISTS().to(DEV).eval()
    clip = get_clip(DEV)

    xu8 = [(x.permute(1, 2, 0).numpy() * 255).astype(np.uint8) for x in x01]
    yu8 = [(y.permute(1, 2, 0).numpy() * 255 + 0.5).astype(np.uint8) for y in y01]
    gt = np.concatenate([miou_maps(proc, seg, xu8[s:s + CHUNK])
                         for s in range(0, n, CHUNK)], 0)
    rm = np.concatenate([miou_maps(proc, seg, yu8[s:s + CHUNK])
                         for s in range(0, n, CHUNK)], 0)
    mi = float(np.mean([miou(g, r) for g, r in zip(gt, rm)]))

    psnr_l, lp_l, ds_l, cl_l = [], [], [], []
    with torch.no_grad():
        for i in range(n):
            a01 = x01[i:i + 1].to(DEV)
            b01 = y01[i:i + 1].to(DEV)
            a11, b11 = a01 * 2 - 1, b01 * 2 - 1
            psnr_l.append(compute_psnr(a11, b11))
            lp_l.append(float(lpm(a11, b11).mean()))
            ds_l.append(float(dsm(a01, b01, batch_average=True)))
            cl_l.append(float((clip.encode_for_verification(a11) *
                               clip.encode_for_verification(b11)).sum(-1).mean()))

    from torchmetrics.image.fid import FrechetInceptionDistance
    fm = FrechetInceptionDistance(feature=2048, normalize=True).to(DEV)
    real = x01.to(DEV)
    fake = y01.to(DEV)
    with torch.no_grad():
        for i in range(0, n, 32):
            fm.update(real[i:i + 32].clamp(0, 1), real=True)
            fm.update(fake[i:i + 32].clamp(0, 1), real=False)
        rfid = float(fm.compute())

    row = dict(psnr=float(np.mean(psnr_l)), lpips=float(np.mean(lp_l)),
               dists=float(np.mean(ds_l)), clip=float(np.mean(cl_l)),
               miou=mi, rfid=rfid, n=n)
    print('RESULT_CDDM6 PSNR=%.2f LPIPS=%.4f DISTS=%.4f CLIP=%.4f mIoU=%.4f rFID=%.1f'
          % (row['psnr'], row['lpips'], row['dists'], row['clip'],
             row['miou'], row['rfid']), flush=True)
    with open(OUT, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print('saved -> %s' % OUT)


if __name__ == '__main__':
    main()

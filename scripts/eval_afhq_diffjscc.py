"""DINOv2 similarity for the DiffJSCC row of the DIV2K table.

The other seven systems are scored by eval_div2k_dino.py.  DiffJSCC needs its
own pass because its receiver is a 50-step ControlLDM, not a single forward:
results/div2k_full_8sys.csv takes the DiffJSCC row from
results/diffjscc_div2k_ms.csv, which was produced by eval_diffjscc_full.py.
That script does not dump reconstructions, so the only way to add a metric
afterwards is to run the post-processor again.

Protocol identical to eval_diffjscc_full.py: same front end, same checkpoint,
same 50 steps, strength 1.0, wavelet colour fix, 512->256 resize.

Usage:
    python scripts/eval_div2k_dino_diffjscc.py --num 200 --steps 50
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import argparse
import csv
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
DJS = os.path.join(ROOT, 'baselines/DiffJSCC-main')
sys.path.insert(0, DJS)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from model.cldm import ControlLDM                 # noqa: E402
from model.deepjscc_cnn import DeepJSCC            # noqa: E402
from inference_cldm import process                 # noqa: E402

CKPT_DIR = os.path.join(DJS, 'checkpoint')
FRONT = os.path.join(DJS, 'logs/afhq256_bw05/version_1/checkpoints/step=30000.ckpt')
TEST = os.path.join(DATA, 'splits/afhq_256/test')
DINO_REPO = 'C:/Users/admin/.cache/torch/hub/facebookresearch_dinov2_main'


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
        x01 = x01.to(self.dev)
        while x01.dim() > 4:
            x01 = x01.squeeze(0)
        if x01.dim() == 3:
            x01 = x01.unsqueeze(0)
        h, w = x01.shape[-2:]
        if h >= 224 and w >= 224:
            top, left = (h - 224) // 2, (w - 224) // 2
            x = x01[..., top:top + 224, left:left + 224]
        else:
            x = F.interpolate(x01, size=(224, 224), mode='bicubic',
                              align_corners=False)
        x = (x.clamp(0, 1) - self.mean) / self.std
        return F.normalize(self.m(x), p=2, dim=-1)

    @torch.no_grad()
    def sim(self, x01, y01):
        return float((self.feat(x01) * self.feat(y01)).sum(-1).mean())


def load_front(dev, snr):
    m = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384, n_downsample=5,
                 norm='batch', init_type='normal', init_gain=0.02, C_channel=2,
                 output_nc=3, n_blocks_E=4, n_blocks_D=4,
                 SNR_low=snr, SNR_high=snr, loss_type='MSE', channel='AWGN')
    m.load_state_dict(torch.load(FRONT, map_location='cpu',
                                 weights_only=False)['state_dict'])
    return m.to(dev).eval()


class FixedControl(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.ctrl, self.snr = None, 10.0

    def forward(self, x):
        return (self.ctrl.to(x.device, x.dtype),
                torch.full((x.shape[0], 1), self.snr, device=x.device), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--snrs', default='-5,-2.5,0,2.5,5,7.5,10')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results',
                                                  'afhq_diffjscc.csv'))
    args = ap.parse_args()
    dev = args.device
    snrs = [float(s) for s in args.snrs.split(',')]

    dino = DINO(dev)
    model = ControlLDM.from_pretrained(CKPT_DIR)
    model.eval().to(dev)
    guard = FixedControl()
    model.preprocess_model = guard

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=t)
    dl = DataLoader(torch.utils.data.Subset(ds, range(args.num)),
                    batch_size=1, shuffle=False, num_workers=0)

    rows = []
    for snr in snrs:
        front = load_front(dev, snr)
        guard.snr = snr
        acc = []
        for i, (x01, _) in enumerate(dl):
            x01 = x01.to(dev)
            with torch.no_grad():
                y01 = front(x01)[0].clamp(0, 1)
            ctrl512 = TF.resize(y01, [512, 512], antialias=True)
            guard.ctrl = ctrl512
            inp = (ctrl512[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            preds, _, _ = process(model, [inp], steps=args.steps, strength=1.0,
                                  color_fix_type='wavelet', cond_fn=None)
            ref512 = torch.from_numpy(preds[0]).permute(2, 0, 1).float().to(dev) / 255
            ref256 = TF.resize(ref512.unsqueeze(0), [256, 256], antialias=True)
            acc.append(dino.sim(x01, ref256))
            if (i + 1) % 20 == 0:
                print('  SNR %+5.1f  %d/%d' % (snr, i + 1, len(dl)), flush=True)
        rows.append(['diffjscc', snr, round(float(np.mean(acc)), 5)])
        print('diffjscc SNR %+5.1f  DINO %.4f' % (snr, np.mean(acc)), flush=True)
        del front
        torch.cuda.empty_cache()

    with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['system', 'snr_db', 'dino'])
        w.writerows(rows)
    print('saved ->', args.out)


if __name__ == '__main__':
    main()

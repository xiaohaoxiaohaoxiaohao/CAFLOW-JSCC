"""CDDM with and without its diffusion stage, on the same 200 images.

The qualitative caption needs the same-method gain of the diffusion receiver:
encoder -> AWGN -> decoder, no sampling, versus the full pipeline.  Both are
scored exactly as in eval_cddm_six.py.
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

CDDM = os.path.join(ROOT, 'baselines/cddm/CDDM')
ROOT = ROOT
RUN = os.path.join(ROOT, 'baselines/cddm/run_1_3072')
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache'))
sys.path.insert(0, CDDM)
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

from Autoencoder.net.encoder import JSCC_Encoder       # noqa: E402
from Autoencoder.net.decoder import JSCC_Decoder       # noqa: E402

EMBED = [128, 192, 256, 320, 320]
DEPTHS = [2, 2, 6, 2, 2]
HEADS = [4, 6, 8, 10, 10]
TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
DEV = 'cuda:0'


def load_state(path):
    sd = torch.load(path, map_location=DEV, weights_only=False)
    out = {}
    for k, v in sd.items():
        for pre in ('encoder.', 'decoder.'):
            if k.startswith(pre):
                k = k[len(pre):]
        out[k] = v
    return out


@torch.no_grad()
def main():
    torch.manual_seed(0)
    enc = JSCC_Encoder(img_size=(256, 256), patch_size=2, in_chans=3,
                       embed_dims=EMBED, depths=DEPTHS, num_heads=HEADS, C=2,
                       window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                       norm_layer=torch.nn.LayerNorm, patch_norm=True).to(DEV)
    dec = JSCC_Decoder(img_size=(256, 256), embed_dims=EMBED[::-1],
                       depths=DEPTHS[::-1], num_heads=HEADS[::-1], C=2,
                       window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                       norm_layer=torch.nn.LayerNorm, patch_norm=True).to(DEV)
    enc.load_state_dict(load_state(os.path.join(RUN, 'encoder.pt')))
    dec.load_state_dict(load_state(os.path.join(RUN, 'decoder.pt')))
    enc.eval(); dec.eval()

    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                             transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=tf)
    n = 200
    outs = []
    for i in range(n):
        x01 = ds[i][0].unsqueeze(0).to(DEV)
        f = enc(x01)
        pwr = torch.mean(f ** 2) * 2
        y = f / torch.sqrt(pwr)
        sig = np.sqrt(1.0 / (2 * 10 ** (10.0 / 10)))
        flat = y[:, :, :4, :] + 1j * y[:, :, 4:, :]
        flat = flat + (torch.randn_like(flat.real) + 1j * torch.randn_like(flat.real)) * sig
        yn = torch.cat((torch.real(flat), torch.imag(flat)), dim=2) * torch.sqrt(pwr)
        outs.append(dec(yn).clamp(0, 1).cpu())
    y01 = torch.cat(outs)

    from eval_vae import compute_psnr
    import lpips
    from DISTS_pytorch import DISTS
    from compute_metrics import get_clip
    lpm = lpips.LPIPS(net='alex').to(DEV).eval()
    dsm = DISTS().to(DEV).eval()
    clip = get_clip(DEV)
    x01 = torch.stack([ds[i][0] for i in range(n)])

    ps, lp, ds_, cl = [], [], [], []
    for i in range(n):
        a = x01[i:i + 1].to(DEV) * 2 - 1
        b = y01[i:i + 1].to(DEV) * 2 - 1
        ps.append(compute_psnr(a, b))
        lp.append(float(lpm(a, b).mean()))
        ds_.append(float(dsm((a + 1) / 2, (b + 1) / 2, batch_average=True)))
        cl.append(float((clip.encode_for_verification(a) *
                         clip.encode_for_verification(b)).sum(-1).mean()))
    row = dict(variant='cddm_jscc_only', n=n, psnr=float(np.mean(ps)),
               lpips=float(np.mean(lp)), dists=float(np.mean(ds_)),
               clip=float(np.mean(cl)))
    print('CDDM jscc-only (no diffusion): PSNR %.2f  LPIPS %.4f  DISTS %.4f  CLIP %.4f'
          % (row['psnr'], row['lpips'], row['dists'], row['clip']), flush=True)
    with open(os.path.join(RUN, 'cddm_jscc_only.csv'), 'w', newline='',
              encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader(); w.writerow(row)


if __name__ == '__main__':
    main()

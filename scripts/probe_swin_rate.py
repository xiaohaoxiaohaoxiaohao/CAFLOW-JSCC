"""Which rate was this checkpoint trained at?

SwinJSCC's rate-adaptive encoder keeps the top-C channels by a learned score,
so the parameter shapes do not depend on C -- two checkpoints trained at
different rates are byte-identical in structure. But the score network is only
ever shown the C it was trained with, so the model scores best at its own C and
degrades at C values it has never seen.

Run the checkpoint at every candidate C on the same images and report PSNR.
The argmax is the training rate.

Usage:
    python scripts/probe_swin_rate.py --ckpt <path> --num 16
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import argparse
import os
import sys

import numpy as np
import torch
from torchvision import datasets, transforms

ROOT = ROOT
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')


def build_swin(path, dev):
    import types
    sys.path.insert(0, os.path.join(ROOT, 'baselines/SwinJSCC-main'))
    from net.network import SwinJSCC
    enc = dict(model='SwinJSCC_w/_SAandRA', img_size=(256, 256), patch_size=2, in_chans=3,
               embed_dims=[96, 128, 192, 256, 320], depths=[2, 2, 2, 2, 2],
               num_heads=[3, 4, 6, 8, 10], C=None, window_size=8, mlp_ratio=4.,
               qkv_bias=True, qk_scale=None, norm_layer=torch.nn.LayerNorm,
               patch_norm=True)
    dec = {k: v for k, v in enc.items() if k not in ('patch_size', 'in_chans')}
    dec['embed_dims'] = [320, 256, 192, 128, 96]
    dec['num_heads'] = [10, 8, 6, 4, 3]
    cfg = types.SimpleNamespace(encoder_kwargs=enc, decoder_kwargs=dec, logger=None,
                                pass_channel=True, downsample=5, norm=False,
                                device=dev, CUDA=True)
    a = types.SimpleNamespace(multiple_snr='-5,0,5,10', C='2',
                              model='SwinJSCC_w/_SAandRA', distortion_metric='MSE',
                              trainset='DIV2K', channel_type='awgn', logger=None)
    net = SwinJSCC(a, cfg).to(dev)
    net.load_state_dict(torch.load(path, map_location='cpu'))
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--num', type=int, default=16)
    ap.add_argument('--snr', type=float, default=10.0)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()

    net = build_swin(args.ckpt, args.device)
    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=t)

    print('%-6s %8s %8s %10s' % ('C', 'K', 'rho', 'PSNR'), flush=True)
    for C in (2, 4, 8, 16):
        ps = []
        with torch.no_grad():
            for i in range(args.num):
                x = ds[i][0].unsqueeze(0).to(args.device)
                out = net(x, given_SNR=args.snr, given_rate=C)
                y = (out[0] if isinstance(out, tuple) else out).clamp(0, 1)
                ps.append(float((10 * torch.log10(1.0 / ((x - y) ** 2).mean())).item()))
        print('%-6d %8d %8s %10.3f' % (C, C * 64, '1/%d' % (65536 // (C * 64)),
                                       float(np.mean(ps))), flush=True)


if __name__ == '__main__':
    main()

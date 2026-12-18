"""Strip a raw LDSC training checkpoint down to what evaluation loads.

Training checkpoints carry the Adam moments and an EMA copy, which roughly
quadruple the file size:

    raw     json keys: step, jscc, diffusion_model, optimizer, ema_params   ~1.6 GB
    slim    json keys: step, jscc, diffusion_model                          ~400 MB

`src/eval_vae.py` only reads `ckpt['jscc']` and `ckpt['diffusion_model']`, so the
slim file is a drop-in replacement under the same name.

Usage:
    python weights/repack_weights.py --ckpt checkpoints_j03_anchor_det/model_vae_050000.pt \
        --out model_vae_050000_slim.pt [--fp16]
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--fp16', action='store_true',
                    help='store the tensors in half precision (halves the size; '
                         'cast back to float32 before load_state_dict)')
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    keep = {k: ck[k] for k in ('step', 'jscc', 'diffusion_model') if k in ck}
    if args.fp16:
        for key in ('jscc', 'diffusion_model'):
            keep[key] = {n: t.half() for n, t in keep[key].items()}
    n = sum(t.numel() for key in ('jscc', 'diffusion_model')
            for t in keep[key].values())
    torch.save(keep, args.out)
    print('kept %s -> %s  (%.1f M params)' % (list(keep), args.out, n / 1e6))


if __name__ == '__main__':
    main()

"""Is LDSC's receiver a generator, or a residual refiner?

The two are distinguishable by what happens when the starting point is wrong.

  A generator (JSCGC, diffusion) starts from x_T ~ N(0, I) and is CONDITIONED on
  the received signal. Replace the condition and you still get a plausible
  image; replace the STARTING POINT and nothing changes, because the starting
  point was always noise.

  A residual refiner starts from z_hat and adds (1-t)*v(z_hat, ...). Its output
  is anchored to the received latent: the conditioning and the start are the
  same tensor. Feed it pure noise and it has no anchor, so the output should
  collapse.

LDSC's inference is
    z_rec = z_hat + (1-t) * v_theta(z_hat, t, snr, z_cond=z_hat)
where z_hat appears both as the state being integrated AND as the conditioning.
That is the refiner form. This script checks it empirically by running the same
model with three different z_hat:

    real     z_hat = JSCC(z_0)          -- the normal path
    noise    z_hat = sigma * N(0, I)    -- no anchor at all
    shuffle  z_hat = JSCC(z_0[perm])    -- anchor present but wrong image

If 'noise' decodes to something image-like, the network has learned a genuine
prior over latents and the generation framing is defensible. If it decodes to
noise, the network is a refiner and the framing is not.

Usage:
    python scripts/probe_is_it_a_generator.py --preset celeba --num 8
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, argparse
import numpy as np
import torch
import yaml
from torchvision import datasets, transforms
from PIL import Image

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_vae import VAEEvaluator, compute_psnr          # noqa: E402

PRESETS = {
    'div2k': dict(
        ckpt=os.path.join(ROOT, 'checkpoints_vae_div2k/model_vae_050000.pt'),
        config=os.path.join(ROOT, 'configs/vae_div2k.yaml'),
        decoder=os.path.join(ROOT, 'checkpoints_vae_decoder_ft_div2k/decoder_ft.pt'),
        joint=None,
        data=os.path.join(DATA, 'splits/div2k_256/test')),
    'celeba': dict(
        ckpt=os.path.join(ROOT, 'checkpoints_vae_j03_cap/model_vae_048000.pt'),
        config=os.path.join(ROOT, 'configs/vae_j03_cap.yaml'),
        decoder=None,
        joint=None,
        data=os.path.join(DATA, 'splits/celeba_hq_256/test')),
}


def save(x, path):
    a = ((x.clamp(-1, 1) + 1) / 2).permute(1, 2, 0).float().cpu().numpy()
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--preset', default='celeba', choices=sorted(PRESETS))
    ap.add_argument('--num', type=int, default=8)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--snr', type=float, default=10.0)
    ap.add_argument('--steps', type=int, default=1)
    args = ap.parse_args()
    p = PRESETS[args.preset]

    cfg = yaml.safe_load(open(p['config'], encoding='utf-8'))
    ev = VAEEvaluator(p['ckpt'], cfg, device=args.device,
                      decoder_ckpt=p['decoder'], joint_ckpt=p['joint'])

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=p['data'], transform=t)
    x, _ = next(iter(torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, range(args.num)), batch_size=args.num,
        shuffle=False, num_workers=0)))
    x = x.to(args.device)
    s = torch.full((x.shape[0],), args.snr, device=args.device)

    out = os.path.join(ROOT, 'results', 'generator_probe', args.preset)
    os.makedirs(out, exist_ok=True)

    with torch.no_grad():
        z0 = ev.vae.encode(x)
        zh = ev.jscc(z0, s)
        # latent scale: the VAE latent has std ~0.87 on CelebA
        sig = float(z0.std())
        perm = torch.randperm(x.shape[0], device=args.device)
        variants = {
            'real':    zh,
            'noise':   torch.randn_like(zh) * sig,
            'shuffle': zh[perm],
        }
        print('latent std = %.3f   steps=%d' % (sig, args.steps))
        print('%-9s %10s %10s   %s' % ('z_hat', 'PSNR(zrec)', 'PSNR(raw)', 'note'))
        for name, z in variants.items():
            zr = ev.reconstruct_latent(z, s, steps=args.steps)
            xr = ev.vae.decode(zr)
            xw = ev.vae.decode(z)
            # PSNR against the TRUE image for that slot
            print('%-9s %10.3f %10.3f   %s'
                  % (name, compute_psnr(x, xr), compute_psnr(x, xw),
                     {'real': 'normal path',
                      'noise': 'no anchor: a generator should still emit a face',
                      'shuffle': 'anchor points at the wrong image'}[name]),
                  flush=True)
            for j in range(x.shape[0]):
                save(xr[j], os.path.join(out, '%s_%02d.png' % (name, j)))
        for j in range(x.shape[0]):
            save(x[j], os.path.join(out, 'truth_%02d.png' % j))
    print('\nwrote %s' % out)


if __name__ == '__main__':
    main()

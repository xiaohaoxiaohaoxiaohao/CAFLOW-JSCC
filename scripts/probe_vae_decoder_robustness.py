"""Is the frozen VAE decoder the architectural ceiling?

The system expands the received signal in two stages:

    128 symbols --[JSCC decoder, trainable]--> 4096 latent --[VAE decoder, FROZEN]--> 196608 pixels

The VAE decoder was pretrained on CLEAN latents (measured std 0.87). At run time
it is handed corrupted ones (total distortion sigma^2 ~ 0.35), i.e. an
out-of-distribution input it was never trained to handle. DeepJSCC by contrast
expands 128 symbols to pixels with a single end-to-end-trained CNN.

This measures the decoder's own robustness: decode a clean latent plus known
Gaussian noise, and see how fast quality falls.

  sigma^2 = 0.000   reproduces the clean ceiling (~28.65 dB measured)
  sigma^2 = 0.348   the JSCC's compression distortion actually present at 10 dB
  sigma^2 = 0.360   total distortion (compression + channel noise)

Read it like this:
  * If the curve is already near the system's 17.8 dB at sigma^2 = 0.36, then no
    amount of work on the JSCC, the DiT, the anchor or the capacity can help --
    the frozen decoder is the binding constraint, and the architecture has to
    change.
  * If it is well above 17.8 there, the decoder is not the bottleneck and the
    lost 2.5 dB to DeepJSCC lies elsewhere.

Nothing is trained or modified.

Usage:
    python scripts/probe_vae_decoder_robustness.py
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, argparse
import numpy as np
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
from vae_wrapper import VAEWrapper                      # noqa: E402
from eval_vae import compute_psnr, compute_ssim         # noqa: E402

DATA = os.path.join(DATA, 'splits/celeba_hq_256/test')
SIGMAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.348, 0.45, 0.6]
MARK = {0.348: '  <- JSCC compression distortion (10 dB)',
        0.36: '  <- total distortion'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--num', type=int, default=300)
    ap.add_argument('--batch', type=int, default=8)
    args = ap.parse_args()

    vae = VAEWrapper(model_id="stabilityai/sd-vae-ft-mse", device=args.device)
    vae.eval()

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5]*3, [0.5]*3)])
    ds = datasets.ImageFolder(root=DATA, transform=t)
    loader = DataLoader(torch.utils.data.Subset(ds, range(args.num)),
                        batch_size=args.batch, shuffle=False, num_workers=0)

    acc = {s: [] for s in SIGMAS}
    ssim_acc = {s: [] for s in SIGMAS}
    n = 0
    g = torch.Generator(device=args.device).manual_seed(0)

    with torch.no_grad():
        for x, _ in loader:
            x = x.to(args.device)
            z0 = vae.encode(x)
            for s in SIGMAS:
                if s == 0.0:
                    zn = z0
                else:
                    zn = z0 + torch.randn(z0.shape, generator=g,
                                          device=args.device) * (s ** 0.5)
                xh = vae.decode(zn)
                acc[s].append(compute_psnr(x, xh))
                ssim_acc[s].append(compute_ssim(x, xh))
            n += x.shape[0]

    print('frozen VAE decoder robustness   (%d test images)' % n)
    print('latent clean std = %.3f' % float(z0.std()))
    print()
    print('%-10s %10s %10s  %s' % ('sigma^2', 'PSNR', 'SSIM', ''))
    print('-' * 62)
    for s in SIGMAS:
        print('%-10.3f %10.2f %10.4f%s' % (s, float(np.mean(acc[s])),
                                           float(np.mean(ssim_acc[s])),
                                           MARK.get(s, '')))

    # how much of the loss to DeepJSCC does the decoder already explain?
    base = float(np.mean(acc[0.0]))
    at_sys = float(np.mean(acc[0.348]))
    print()
    print('clean ceiling            %.2f dB' % base)
    print('at sigma^2 = 0.348       %.2f dB   (drop %.2f dB)' % (at_sys, base - at_sys))
    print('your system measures     17.69-17.96 dB')
    print()
    if at_sys <= 18.5:
        print('=> the frozen decoder alone lands at/near the system number.')
        print('   The 2.5 dB gap to DeepJSCC is architectural, not tuning:')
        print('   the JSCC / DiT / anchor / capacity knobs cannot recover it.')
    else:
        print('=> the decoder still has headroom at the operating distortion.')
        print('   The gap is elsewhere; keep working the JSCC/DiT side.')


if __name__ == '__main__':
    main()

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
"""Can the frozen decoder's robustness be repaired by fine-tuning it?

Established by the two probes:
  * probe_vae_decoder_robustness.py -- decode(z0 + isotropic noise) falls from
    28.64 dB at sigma^2=0 to 15.29 dB at sigma^2=0.348. Steep.
  * probe_error_shape_vs_isotropic.py -- the JSCC's real error is BETTER
    tolerated than isotropic noise of equal variance (16.48 vs 15.20 dB), so the
    error SHAPE is not the problem. Only the magnitude is.

So the lever left is the decoder itself: it was pretrained only on clean
latents (std ~0.87) and is being handed latents with ~0.35 extra variance.
This fine-tunes the DECODER ONLY (the encoder stays frozen, which keeps the
"frozen encoder" property that distinguishes this line from LF's jointly
trained RVQ-VAE) with noise-augmented latents, then re-measures the curve.

The thing to watch: fine-tuning on noisy latents can WEAKEN the clean path.
Both are therefore reported -- a gain on corrupted inputs that costs clean
reconstruction is not obviously a win.

Nothing here writes to the original VAE; the tuned decoder is saved separately.

Usage:
    python scripts/finetune_vae_decoder_robust.py [--steps 2000]
"""
import sys, os, argparse, random
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
from vae_wrapper import VAEWrapper                       # noqa: E402
from eval_vae import compute_psnr, compute_ssim          # noqa: E402

TRAIN = os.path.join(DATA, 'splits/celeba_hq_256/train')
TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
OUT = os.path.join(ROOT, 'checkpoints_vae_decoder_ft')
# 0.468 and 0.728 are the ACTUAL total distortions at 0 dB and -5 dB
# (compression 0.348 + channel P_s/gamma), i.e. the two points where the
# original U[0.05,0.45] training range is exceeded.
SIG2_EVAL = [0.0, 0.1, 0.2, 0.348, 0.5, 0.65, 0.73]


def make_loader(root, n, bs, shuffle):
    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5]*3, [0.5]*3)])
    ds = datasets.ImageFolder(root=root, transform=t)
    return DataLoader(torch.utils.data.Subset(ds, range(n)), batch_size=bs,
                      shuffle=shuffle, num_workers=2, drop_last=True)


@torch.no_grad()
def curve(vae, loader, n_img=150):
    """PSNR at each sigma^2, plus the clean baseline."""
    vae.vae.eval()
    g = torch.Generator(device=vae.device).manual_seed(0)
    acc = {s: [] for s in SIG2_EVAL}
    seen = 0
    for x, _ in loader:
        x = x.to(vae.device)
        z0 = vae.encode(x)
        for s in SIG2_EVAL:
            zn = z0 if s == 0 else z0 + torch.randn(z0.shape, generator=g,
                                                     device=vae.device) * (s ** 0.5)
            acc[s].append(compute_psnr(x, vae.decode(zn)))
        seen += x.shape[0]
        if seen >= n_img:
            break
    return {s: float(np.mean(v)) for s, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--w-lpips', type=float, default=0.5)
    ap.add_argument('--sig-lo', type=float, default=0.05)
    ap.add_argument('--sig-hi', type=float, default=0.45)
    ap.add_argument('--clean-frac', type=float, default=0.0,
                    help='fraction of samples trained at sigma^2 = 0 (clean '
                         'latents). The stock adaptation saw no clean input at '
                         'all and paid for it: decode(z_0) falls from 29.03 to '
                         '24.86 dB. Raising this asks for a decoder that keeps '
                         'the clean path while staying robust.')
    # Dataset/output overrides so a second dataset gets the SAME recipe rather
    # than inheriting CelebA's adapted decoder. Reusing checkpoints_vae_decoder_ft
    # on DIV2K would confound "the method works" with "the decoder was fitted to
    # faces"; each dataset must be adapted from the stock decoder independently.
    ap.add_argument('--train-dir', default=TRAIN)
    ap.add_argument('--encoder-ckpt', default='',
                    help='encoder_tuned.pt from the encoder-unfreezing run; '
                         'empty keeps the stock SD-VAE encoder')
    ap.add_argument('--test-dir', default=TEST)
    ap.add_argument('--seed', type=int, default=0,
                    help='Seeds torch/numpy/random. The noise generator is already '
                         'pinned to 0 (line 56) but the loader shuffle walks the '
                         'global RNG, which was never seeded -- so repeats of this '
                         'script differed silently and a single run could not be '
                         'distinguished from a lucky draw.')
    ap.add_argument('--out-dir', default=OUT)
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    vae = VAEWrapper(model_id="stabilityai/sd-vae-ft-mse", device=args.device)
    if args.encoder_ckpt:
        _ek = torch.load(args.encoder_ckpt, map_location='cpu', weights_only=False)
        vae.vae.encoder.load_state_dict(_ek['encoder'])
        vae.vae.quant_conv.load_state_dict(_ek['quant_conv'])
        print('  [encoder] tuned weights from %s' % args.encoder_ckpt)

    # VAEWrapper.__init__ sets requires_grad=False on EVERY parameter (line 76),
    # because the whole project treats the VAE as frozen. The first run of this
    # script forgot to undo that for the decoder, so the 49.49M "trainable"
    # parameters were all frozen, p.grad stayed None, AdamW skipped them, and
    # 2000 steps changed nothing -- the before/after curves came out exactly
    # equal. Explicitly re-enable the decoder here and assert it took effect.
    for p in vae.vae.decoder.parameters():
        p.requires_grad = True
    for p in vae.vae.post_quant_conv.parameters():
        p.requires_grad = True
    dec_params = [p for p in list(vae.vae.decoder.parameters())
                  + list(vae.vae.post_quant_conv.parameters()) if p.requires_grad]
    n_dec = sum(p.numel() for p in dec_params)
    assert n_dec > 1e7, 'decoder not unfrozen (%d trainable)' % n_dec
    frozen = sum(p.numel() for p in vae.vae.parameters() if p.requires_grad) - n_dec
    assert frozen == 0, 'something other than the decoder is trainable (%d params)' % frozen
    print('trainable: decoder %.2f M   (encoder frozen, verified)' % (n_dec / 1e6))

    # LPIPS: SD-VAE was originally trained with MSE + LPIPS, and MSE alone drives
    # the decoder toward the conditional mean, i.e. blur. Weight kept modest so
    # the run stays a robustness fix rather than a full retrain.
    import lpips as _lpips
    lp = _lpips.LPIPS(net='alex').to(args.device).eval()
    for p in lp.parameters():
        p.requires_grad = False

    opt = torch.optim.AdamW(dec_params, lr=args.lr, betas=(0.9, 0.99))
    tr = make_loader(args.train_dir, 3000, args.batch, shuffle=True)
    te = make_loader(args.test_dir, 300, args.batch, shuffle=False)

    print('\nBEFORE fine-tuning:')
    before = curve(vae, te)
    for s in SIG2_EVAL:
        print('   sigma^2=%-7.3f  PSNR=%6.2f dB' % (s, before[s]))

    # snapshot the decoder so the run can prove it actually trained
    w0 = {k: v.clone() for k, v in vae.vae.decoder.state_dict().items()}

    print('\nfine-tuning (%d steps, sigma^2 ~ U[%.2f, %.2f])...' % (args.steps, args.sig_lo, args.sig_hi))
    vae.vae.train()
    it = iter(tr)
    run = []
    for step in range(1, args.steps + 1):
        try:
            x, _ = next(it)
        except StopIteration:
            it = iter(tr); x, _ = next(it)
        x = x.to(args.device)
        with torch.no_grad():
            z0 = vae.encode(x)
        # per-sample sigma, so the decoder sees the whole operating range
        s2 = torch.empty(x.shape[0], 1, 1, 1, device=args.device).uniform_(
            args.sig_lo, args.sig_hi)
        if args.clean_frac > 0:
            keep_clean = (torch.rand(x.shape[0], 1, 1, 1, device=args.device)
                          < args.clean_frac)
            s2 = torch.where(keep_clean, torch.zeros_like(s2), s2)
        zn = z0 + torch.randn_like(z0) * s2.sqrt()
        # decode_with_grad, not decode: the latter is wrapped in @torch.no_grad().
        # Its docstring assumes frozen decoder params (grad only to z), but with
        # requires_grad=True on the decoder the gradient also accumulates on the
        # decoder parameters, which is what is being trained here.
        xh = vae.decode_with_grad(zn)
        loss = F.mse_loss(xh, x) + args.w_lpips * lp(xh, x).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(dec_params, 1.0)
        opt.step()
        run.append(float(loss))
        if step % 200 == 0:
            print('   step %5d  mse=%.5f' % (step, np.mean(run[-200:])), flush=True)

    print('\nAFTER fine-tuning:')
    after = curve(vae, te)
    print('   %-10s %10s %10s %8s' % ('sigma^2', 'before', 'after', 'delta'))
    for s in SIG2_EVAL:
        print('   %-10.3f %10.2f %10.2f %+8.2f' % (s, before[s], after[s], after[s] - before[s]))

    # Self-check: the first version of this script silently trained nothing
    # because the decoder was still frozen, and the before/after curves came
    # out bit-identical. Refuse to report a result in that case.
    wdiff = max(float((w0[k].float() - vae.vae.decoder.state_dict()[k].float()).abs().max())
                for k in w0 if w0[k].dtype.is_floating_point)
    print('\nweight-change check: max |decoder_after - decoder_before| = %.3e' % wdiff)
    if wdiff == 0.0:
        raise SystemExit('ERROR: decoder weights unchanged -- training was a no-op')
    print('  -> weights moved, the run is real')

    os.makedirs(args.out_dir, exist_ok=True)
    torch.save({'decoder': vae.vae.decoder.state_dict(),
                'post_quant_conv': vae.vae.post_quant_conv.state_dict(),
                'steps': args.steps, 'sig_range': (args.sig_lo, args.sig_hi),
                'before': before, 'after': after},
               os.path.join(args.out_dir, 'decoder_ft.pt'))
    print('\nsaved -> %s' % os.path.join(args.out_dir, 'decoder_ft.pt'))
    print()
    print('read: a large positive delta at sigma^2=0.348 with ~0 at sigma^2=0')
    print('      means the fix works and costs nothing on clean inputs.')
    print('      A negative delta at sigma^2=0 means clean reconstruction was')
    print('      damaged -- the tradeoff has to be weighed, not just the peak.')


if __name__ == '__main__':
    main()

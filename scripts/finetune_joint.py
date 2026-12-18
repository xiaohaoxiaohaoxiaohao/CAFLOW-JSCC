import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
"""Joint adaptation of the DiT and the VAE decoder, with the JSCC frozen.

Where this comes from
---------------------
Decoder-only adaptation (finetune_vae_decoder_robust.py) recovered +7.4 dB in
isolation at the operating distortion, but end-to-end PSNR did not move
(-0.03 dB at 10 dB). The reason is co-adaptation: the JSCC and DiT were jointly
trained around the STOCK decoder and had learned to compensate for its specific
weaknesses; swapping the decoder invalidated that compensation. The same
mechanism showed up earlier when freezing the JSCC cut the DiT's contribution
from +1.42 to +0.43 dB.

So the components have to be adapted together. This trains DiT + decoder on the
full forward path while keeping the JSCC frozen -- which preserves the
"frozen, plug-and-play encoder" property that distinguishes this line from
LF's jointly retrained RVQ-VAE.

Forward path (exactly the inference path, so nothing is mismatched at test time)

    x -> VAE.encode -> z0
      -> JSCC(z0, snr) -> z_hat                  [JSCC frozen]
      -> DiT(z_hat, t(snr), z_cond=z_hat) -> v
      -> z_rec = z_hat + (1-t)*v
      -> VAE.decode(z_rec) -> x_hat

    loss = MSE(x_hat, x) + w_lpips*LPIPS(x_hat, x) + w_lat*MSE(z_rec, z0)

The latent term keeps the DiT near the velocity objective it was trained on,
rather than letting the pixel term drag it somewhere unrecoverable.

Reads:
  before  -- the frozen checkpoint's own numbers (already measured: 17.66 PSNR /
             0.4688 LPIPS at 10 dB with the decoder-only adaptation)
  after   -- the same metrics on the held-out test split

Watch for the same failure as last time: verify the weights actually moved.
The decoder-only run silently trained nothing because VAEWrapper freezes every
parameter at load time.

Usage:
    python scripts/finetune_joint.py [--steps 3000]
"""
import sys, os, argparse, json, random
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
from eval_vae import VAEEvaluator, compute_psnr, compute_ssim   # noqa: E402
from flow_matching import snr_to_anchor_time                    # noqa: E402

CKPT = os.path.join(ROOT, 'checkpoints_vae_j03_cap/model_vae_048000.pt')
CFG = os.path.join(ROOT, 'configs/vae_j03_cap.yaml')
DEC_FT = os.path.join(ROOT, 'checkpoints_vae_decoder_ft/decoder_ft.pt')
TRAIN = os.path.join(DATA, 'splits/celeba_hq_256/train')
TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
OUT = os.path.join(ROOT, 'checkpoints_vae_joint_ft')
SNR_LO, SNR_HI = -5.0, 25.0


def make_loader(root, n, bs, shuffle):
    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5]*3, [0.5]*3)])
    ds = datasets.ImageFolder(root=root, transform=t)
    return DataLoader(torch.utils.data.Subset(ds, range(n)), batch_size=bs,
                      shuffle=shuffle, num_workers=2, drop_last=True)


@torch.no_grad()
def evaluate(ev, loader, snrs=(0.0, 10.0, 25.0), n_img=200, lp=None):
    ev.vae.vae.eval(); ev.model.eval()
    out = {}
    for snr in snrs:
        ps, ss, ls = [], [], []
        seen = 0
        for x, _ in loader:
            x = x.to(ev.device)
            z0 = ev.vae.encode(x)
            zh = ev.jscc(z0, torch.full((x.shape[0],), snr, device=ev.device))
            t = snr_to_anchor_time(torch.full((x.shape[0],), snr, device=ev.device))
            ti = ev.flow._t_to_index(t)
            v = ev.model(zh, ti, snr_db=torch.full((x.shape[0],), snr, device=ev.device),
                         z_cond=zh)
            zr = zh + (1.0 - t.view(-1, 1, 1, 1)) * v
            xh = ev.vae.decode(zr)
            ps.append(compute_psnr(x, xh)); ss.append(compute_ssim(x, xh))
            if lp is not None:
                ls.append(float(lp(xh, x).mean()))
            seen += x.shape[0]
            if seen >= n_img:
                break
        out[snr] = dict(psnr=float(np.mean(ps)), ssim=float(np.mean(ss)),
                        lpips=float(np.mean(ls)) if ls else None)
    return out


# Radial error-to-signal ratio of the received latent, measured on DIV2K at
# SNR=10 dB by scripts/probe_spectrum.py (10 bands, band 0 = DC, band 9 =
# Nyquist):
#
#   band      0     1     2     3     4     5     6     7     8     9
#   E/S    0.56  0.65  0.84  0.92  0.96  1.01  1.03  1.04  1.04  1.13
#
# Past band 5 the received latent is more error than signal, i.e. the JSCC has
# stopped transmitting information there and the DiT is being asked to fit
# noise. A flat MSE weights those bands exactly as heavily as the ones carrying
# the image. band_mse down-weights them by 1/(1 + (E/S)^p).
DIV2K_ES = (0.56, 0.65, 0.84, 0.92, 0.96, 1.01, 1.03, 1.04, 1.04, 1.13)
_WMAP_CACHE = {}


def band_mse(pred, target, p):
    """MSE with a radial per-band weight clamp(1 - (E/S)^p, min=0).

    p=0 recovers plain MSE. p=1 zeroes every band whose received latent is more
    error than signal, which by the curve above is bands 5-9.

    Note on why this is necessarily a MILD intervention: E/S sits at 0.96, 1.01,
    1.03, 1.04, 1.04, 1.13 across those bands, i.e. barely above 1. Any monotone
    function of E/S is therefore almost flat exactly where the diagnostic says
    the problem is. The strong version (p=1) is used here precisely because the
    smooth version has nothing to grip.

    Written as a Parseval-equivalent spectral sum so the weight can depend on
    frequency. Normalised so that p=0 reproduces F.mse_loss to numerical
    precision: |FFT|^2 sums to H*W times the spatial energy, so the divisor is
    H*W, not (H*W)^2.
    """
    if not p:
        return F.mse_loss(pred, target)
    H, W = pred.shape[-2], pred.shape[-1]
    key = (H, W, p)
    if key not in _WMAP_CACHE:
        fy = torch.fft.fftfreq(H).view(-1, 1)
        fx = torch.fft.fftfreq(W).view(1, -1)
        r = torch.sqrt(fy ** 2 + fx ** 2)
        r = r / r.max()
        nb = len(DIV2K_ES)
        idx = (r * nb).clamp(max=nb - 1).long()
        es = torch.tensor(DIV2K_ES).view(-1)
        _WMAP_CACHE[key] = (1.0 - es[idx] ** p).clamp(min=0.0)
    w = _WMAP_CACHE[key].to(pred.device, pred.dtype)
    err = pred - target
    E = torch.fft.fft2(err, dim=(-2, -1))
    return ((E.abs() ** 2) * w).mean() / w.mean() / (H * W)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--w-lpips', type=float, default=0.5)
    ap.add_argument('--w-lat', type=float, default=0.3)
    ap.add_argument('--unfreeze-jscc', action='store_true',
                    help='also train the JSCC in stage 3. The delivered system '
                         'keeps it frozen; this cell gives the encoder the same '
                         'perceptual gradient the pixel-domain baselines get.')
    ap.add_argument('--decoder-ckpt', default=DEC_FT,
                    help='starting decoder; pass "" to start from the stock VAE '
                         'decoder (used for a dataset that has no adapted one yet)')
    ap.add_argument('--encoder-ckpt', default='',
                    help='encoder_tuned.pt from the encoder-unfreezing run; '
                         'empty keeps the stock SD-VAE encoder')
    ap.add_argument('--ckpt', default=CKPT, help='JSCC+DiT training checkpoint')
    ap.add_argument('--config', default=CFG)
    ap.add_argument('--train-dir', default=TRAIN)
    ap.add_argument('--test-dir', default=TEST,
                    help='held-out split used for the before/after readout. Must be '
                         'overridden together with --train-dir: leaving it at the '
                         'CelebA default while training on DIV2K would report a '
                         'cross-dataset number as if it were the dataset\'s own.')
    ap.add_argument('--out-dir', default=OUT)
    ap.add_argument('--tag', default='',
                    help='Suffix for the output file, so runs with different loss '
                         'weights do not overwrite each other (e.g. --tag wlp2).')
    ap.add_argument('--seed', type=int, default=0,                    help='Seeds torch/numpy/random. The run was previously '
                         'unseeded, so repeats differed silently; with this set, '
                         'a --seed sweep is a real repeatability check rather '
                         'than an uncontrolled draw.')
    ap.add_argument('--gate-lpips', action='store_true',
                    help='weight the LPIPS map by the local variance of the received '
                         'latent: where the codec delivered little information the '
                         'perceptual term is down-weighted, so the decoder falls back '
                         'to blur instead of inventing texture. Motivation: the adapted '
                         'decoder otherwise fills information-poor regions with a fixed '
                         'motif, which LPIPS rewards (measured on DIV2K).')
    ap.add_argument('--gate-strength', type=float, default=1.0,
                    help='0 keeps the unweighted LPIPS, 1 uses the gate as a full weight')
    ap.add_argument('--freq-p', type=float, default=0.0,
                    help='0 = plain MSE on the latent term (the original recipe). '
                         'p>0 applies a radial weight 1/(1+(E/S)^p) to it, using '
                         'the DIV2K error-to-signal curve measured by '
                         'probe_spectrum.py, so bands where the received latent '
                         'is more noise than signal stop driving the gradient.')
    ap.add_argument('--save-every', type=int, default=0,
                    help='0 = only the final checkpoint (the original behaviour). '
                         'A positive N also snapshots every N steps, so the '
                         'trajectory can be inspected without re-running.')
    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    if args.decoder_ckpt == '':
        args.decoder_ckpt = None

    config = yaml.safe_load(open(args.config, encoding='utf-8'))
    ev = VAEEvaluator(args.ckpt, config, device=args.device,
                      decoder_ckpt=args.decoder_ckpt)
    if args.encoder_ckpt:
        # The encoder-unfreezing experiment produces a latent space the stock
        # encoder cannot reproduce, so both the refiner's inputs and the eval
        # inside this script would be meaningless without loading it.
        _ek = torch.load(args.encoder_ckpt, map_location='cpu', weights_only=False)
        ev.vae.vae.encoder.load_state_dict(_ek['encoder'])
        ev.vae.vae.quant_conv.load_state_dict(_ek['quant_conv'])
        print('  [encoder] tuned weights from %s' % args.encoder_ckpt)
    ev.vae.vae.eval()

    import lpips as _lpips
    lp = _lpips.LPIPS(net='alex').to(args.device).eval()
    for p in lp.parameters():
        p.requires_grad = False

    # ---- trainable sets: DiT + decoder, and optionally the JSCC ----
    for p in ev.jscc.parameters():
        p.requires_grad = bool(args.unfreeze_jscc)
    for p in ev.vae.parameters():
        p.requires_grad = False
    for p in ev.vae.vae.decoder.parameters():
        p.requires_grad = True
    for p in ev.vae.vae.post_quant_conv.parameters():
        p.requires_grad = True
    for p in ev.model.parameters():
        p.requires_grad = True

    params = [p for p in list(ev.model.parameters())
              + list(ev.vae.vae.decoder.parameters())
              + list(ev.vae.vae.post_quant_conv.parameters())
              + list(ev.jscc.parameters()) if p.requires_grad]
    n_tr = sum(p.numel() for p in params)
    n_jscc = sum(p.numel() for p in ev.jscc.parameters())
    if args.unfreeze_jscc:
        assert all(p.requires_grad for p in ev.jscc.parameters()), 'JSCC not unfrozen'
        print('trainable: DiT + decoder + JSCC = %.2f M  (encoder sees the perceptual loss)'
              % (n_tr / 1e6))
    else:
        assert all(not p.requires_grad for p in ev.jscc.parameters()), 'JSCC is trainable!'
        print('trainable: DiT + decoder = %.2f M   |   frozen: JSCC %.2f M'
              % (n_tr / 1e6, n_jscc / 1e6))

    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.99))
    tr = make_loader(args.train_dir, 3000, args.batch, shuffle=True)
    te = make_loader(args.test_dir, 400, 4, shuffle=False)

    w0 = {k: v.clone() for k, v in ev.model.state_dict().items()}
    w0d = {k: v.clone() for k, v in ev.vae.vae.decoder.state_dict().items()}

    print('\nBEFORE (current checkpoint):')
    before = evaluate(ev, te, lp=lp)
    for s, m in before.items():
        print('   SNR=%+5.1f  PSNR=%.2f  SSIM=%.4f  LPIPS=%.4f'
              % (s, m['psnr'], m['ssim'], m['lpips']))

    print('\njoint fine-tuning (%d steps, lr=%g, batch=%d)...' % (args.steps, args.lr, args.batch))
    ev.vae.vae.train(); ev.model.train()
    it = iter(tr); run = []
    for step in range(1, args.steps + 1):
        try:
            x, _ = next(it)
        except StopIteration:
            it = iter(tr); x, _ = next(it)
        x = x.to(args.device)
        with torch.no_grad():
            z0 = ev.vae.encode(x)
        snr = torch.empty(x.shape[0], device=args.device).uniform_(SNR_LO, SNR_HI)
        zh = ev.jscc(z0, snr)                       # JSCC frozen
        t = snr_to_anchor_time(snr)
        ti = ev.flow._t_to_index(t)
        v = ev.model(zh, ti, snr_db=snr, z_cond=zh)
        zr = zh + (1.0 - t.view(-1, 1, 1, 1)) * v
        xh = ev.vae.decode_with_grad(zr)

        if args.gate_lpips:
            # local variance of the received latent = how much the codec delivered
            g = zh.detach()
            mu = F.avg_pool2d(g, 3, 1, 1)
            var = (F.avg_pool2d(g * g, 3, 1, 1) - mu * mu).mean(1, keepdim=True).clamp(min=0)
            var = var / (var.amax(dim=(2, 3), keepdim=True) + 1e-6)
            gate_img = F.interpolate(var, size=xh.shape[-2:], mode='bilinear', align_corners=False)
            w = 1.0 - args.gate_strength * (1.0 - gate_img)      # 1 where info is high
            lp_map = lp(xh, x)                                    # [B,1,H,W] spatial
            lp_term = (lp_map * w).mean()
        else:
            lp_term = lp(xh, x).mean()
        loss = (F.mse_loss(xh, x) + args.w_lpips * lp_term
                + args.w_lat * band_mse(zr, z0, args.freq_p))
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        run.append(float(loss))
        if step % 200 == 0:
            print('   step %5d  loss=%.5f' % (step, np.mean(run[-200:])), flush=True)
        # Intermediate snapshots. The end-of-run checkpoint alone cannot say
        # WHEN a failure appears, and the DIV2K run's end state is unusable
        # while both of its halves are individually fine -- which means the
        # question is a trajectory question, not an endpoint question.
        if args.save_every > 0 and step % args.save_every == 0:
            os.makedirs(args.out_dir, exist_ok=True)
            _sp = os.path.join(args.out_dir, 'step%d%s.pt'
                               % (step, ('_' + args.tag) if args.tag else ''))
            torch.save({'model': ev.model.state_dict(),
                        'decoder': ev.vae.vae.decoder.state_dict(),
                        'post_quant_conv': ev.vae.vae.post_quant_conv.state_dict(),
                        'steps': step, 'w_lpips': args.w_lpips,
                        'w_lat': args.w_lat}, _sp)
            print('   [snapshot step %d -> %s]' % (step, os.path.basename(_sp)),
                  flush=True)

    wd = max(float((w0[k].float() - ev.model.state_dict()[k].float()).abs().max())
             for k in w0 if w0[k].dtype.is_floating_point)
    wdd = max(float((w0d[k].float() - ev.vae.vae.decoder.state_dict()[k].float()).abs().max())
              for k in w0d if w0d[k].dtype.is_floating_point)
    print('\nweight-change check: DiT %.3e   decoder %.3e' % (wd, wdd))
    if wd == 0.0 or wdd == 0.0:
        raise SystemExit('ERROR: nothing trained -- aborting before reporting')

    print('\nAFTER (joint fine-tune):')
    after = evaluate(ev, te, lp=lp)
    print('   %-9s %18s %18s' % ('SNR', 'before -> after', 'delta'))
    for s in sorted(before):
        b, a = before[s], after[s]
        print('   %-9.1f PSNR %6.2f -> %6.2f (%+5.2f)   SSIM %.4f -> %.4f (%+.4f)   LPIPS %.4f -> %.4f (%+.4f)'
              % (s, b['psnr'], a['psnr'], a['psnr'] - b['psnr'],
                 b['ssim'], a['ssim'], a['ssim'] - b['ssim'],
                 b['lpips'], a['lpips'], a['lpips'] - b['lpips']))

    os.makedirs(args.out_dir, exist_ok=True)
    _name = 'joint_ft%s.pt' % (('_' + args.tag) if args.tag else '')
    torch.save({'model': ev.model.state_dict(),
                'decoder': ev.vae.vae.decoder.state_dict(),
                'post_quant_conv': ev.vae.vae.post_quant_conv.state_dict(),
                'steps': args.steps, 'w_lpips': args.w_lpips, 'w_lat': args.w_lat,
                'before': before, 'after': after},
               os.path.join(args.out_dir, _name))
    print('\nsaved -> %s' % os.path.join(args.out_dir, _name))


if __name__ == '__main__':
    main()

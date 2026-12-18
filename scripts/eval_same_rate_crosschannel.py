import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
"""Same-rate (1x) comparison under Rayleigh fading, all metrics.

Both entries in this comparison transmit 128 real values per 256x256 image
(CBR 0.001953): LDSC's SwinJSCC and the rate-matched DeepJSCC-CNN. That is the
only pair in this project whose rates actually match.

How fading is applied, and why it is applied the same way to both
------------------------------------------------------------------
The two models hide their channel in different places -- LDSC exposes
`ev.jscc.jscc.channel` as a swappable module, DeepJSCC inlines it in forward().
So neither can simply be told "you are on Rayleigh now"; each needs its own
surgical edit. To keep the comparison honest, both edits do the SAME thing:

    transmit   y = h * z
    receive    z_eq = y / h = z + n/h        with |h| ~ Rayleigh, E[|h|^2] = 1

and both leave the model's own SNR conditioning untouched:

  * LDSC      -- channel module replaced (its SNR conditioning is inside the
                 Swin encoder/decoder, which is not touched).
  * DeepJSCC  -- its `channel == 'Rayleigh'` branch is NOT used, because that
                 branch also widens CSI from [B,1] to [B,3] and the modulation
                 layers were trained for [B,1]; switching would be a shape
                 mismatch, not a channel change. Instead the AWGN CSI path is
                 kept and only h is applied, which is the same edit LDSC gets.

Both models are ZERO-SHOT on Rayleigh: neither was trained on fading. DeepJSCC's
own Rayleigh branch was never trained either, so a rate-matched Rayleigh-trained
DeepJSCC does not exist and cannot be compared here. That is stated in the
output rather than papered over.

Usage:
    python scripts/eval_same_rate_crosschannel.py --num 500
    python scripts/eval_same_rate_crosschannel.py --dump-dir results/fid/recon
"""
import sys, os, argparse, csv
import numpy as np
import torch
import torch.nn as nn
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'baselines', 'DiffJSCC-main'))
from eval_vae import VAEEvaluator, compute_psnr, compute_ssim      # noqa: E402
from compute_metrics import get_clip                               # noqa: E402

TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
OURS_STATS = os.path.join(ROOT, 'checkpoints_jscc_stats/power_norm_stats.pt')
LDSC_CKPT = os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt')
LDSC_CFG = os.path.join(ROOT, 'configs/vae_j03_anchor.yaml')
LDSC_JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt')
DJS_CKPT = os.path.join(ROOT, 'baselines/DiffJSCC-main/logs/jscc256_bw05_split/'
                              'version_0/checkpoints/step=30000.ckpt')


class Fading(nn.Module):
    """y = h*z + n, receiver equalises z_eq = y/h. |h| ~ Rayleigh, E|h|^2 = 1.

    `power` fixes the transmit power to the calibration constant returned by
    power_norm_fix.fix_transmit_power. Without it the noise level is derived
    from mean(z^2) over the batch, which is the batch dependence the paper
    removes; with it the per-image protocol is reproduced exactly.
    """

    def __init__(self, kind='rayleigh', K=10.0, power=None):
        super().__init__()
        self.kind, self.K, self.power = kind, K, power

    def forward(self, z, snr_db):
        if isinstance(snr_db, (int, float)):
            snr_db = torch.tensor([snr_db], device=z.device, dtype=z.dtype)
        elif snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0)
        B, dev = z.shape[0], z.device
        if self.kind == 'awgn':
            h = torch.ones(B, 1, device=dev, dtype=z.dtype)
        else:
            re = torch.randn(B, 1, device=dev, dtype=z.dtype)
            im = torch.randn(B, 1, device=dev, dtype=z.dtype)
            hc = (re + 1j * im) / (2 ** 0.5)
            if self.kind == 'rician':
                los = (self.K / (self.K + 1.0)) ** 0.5
                sca = (1.0 / (self.K + 1.0)) ** 0.5
                hc = los + sca * hc
            h = hc.abs().to(z.dtype)                            # E|h|^2 = 1
        gamma = 10.0 ** (snr_db / 10.0)
        sig = self.power if self.power is not None else z.pow(2).mean()
        npow = (sig / (gamma + 1e-8)).reshape(-1, 1)
        n = torch.randn_like(z) * npow.sqrt()
        return (h * z + n) / h.clamp(min=1e-3)


def _mrc_effective_h(z, snr_db, Nt, Nr, power=None):
    """Nt x Nr MIMO with maximal-ratio combining on a FIXED-RATE link.

    Why not spatial multiplexing: the number of transmitted symbols is fixed at
    128 for both models in this comparison. Splitting them across Nt streams
    keeps the rate identical while introducing inter-stream interference, which
    is strictly worse -- measured, it cost 2 dB. For a fixed rate the only thing
    MIMO can buy is diversity/array gain, which is what MRC over Nt*Nr branches
    gives:

        h_eff = sqrt( sum_{k=1..Nt*Nr} |g_k|^2 ),   g_k ~ CN(0,1)
        E|h_eff|^2 = Nt*Nr,  diversity order Nt*Nr

    Receiver: y = h_eff z + n,  z_eq = y / h_eff  (noise scaled by 1/|h_eff|).
    vs SISO Rayleigh where E|h|^2 = 1 and diversity order is 1.
    """
    if isinstance(snr_db, (int, float)):
        snr_db = torch.tensor([snr_db], device=z.device, dtype=z.dtype)
    elif snr_db.dim() == 0:
        snr_db = snr_db.unsqueeze(0)
    B, dev, dt = z.shape[0], z.device, z.dtype
    L = Nt * Nr
    g = torch.randn(B, 2 * L, device=dev, dtype=dt) / (2 ** 0.5)
    h = g.pow(2).sum(-1, keepdim=True).sqrt()          # [B,1], E[h^2] = L
    gamma = 10.0 ** (snr_db / 10.0)
    sig = power if power is not None else z.pow(2).mean()
    npow = (sig / (gamma + 1e-8)).reshape(-1, 1)
    n = torch.randn_like(z) * npow.sqrt()
    return (h * z + n) / h.clamp(min=1e-3)


class MIMO(nn.Module):
    """Nt x Nr Rayleigh MIMO with MRC, drop-in for LDSC's channel module."""

    def __init__(self, Nt=2, Nr=2, power=None):
        super().__init__()
        self.Nt, self.Nr, self.power = Nt, Nr, power

    def forward(self, z, snr_db):
        return _mrc_effective_h(z, snr_db, self.Nt, self.Nr, self.power)


def deepjscc_rayleigh_forward(self, x):
    """DeepJSCC forward with Rayleigh fading, AWGN CSI convention preserved."""
    SNR = torch.rand(x.shape[0], 1) * (self.SNR_high - self.SNR_low) + self.SNR_low
    SNR = SNR.to(x.device)
    with torch.no_grad():
        CSI = SNR                                     # unchanged [B,1]
    latent = self.E(x, CSI)
    N, C, H, W = latent.shape
    lc = latent[:, :C // 2] + 1j * latent[:, C // 2:]
    pwr = (lc.abs() ** 2).mean((-3, -2, -1), keepdim=True)
    tx = lc / torch.sqrt(pwr)
    with torch.no_grad():
        re = torch.randn(N, 1, 1, 1, device=x.device) / np.sqrt(2)
        im = torch.randn(N, 1, 1, 1, device=x.device) / np.sqrt(2)
        h = (re + 1j * im).abs()                      # Rayleigh, E|h|^2 = 1
        sigma = 10 ** (-SNR / 20)
        noise = (sigma.view(N, 1, 1, 1) / np.sqrt(2)) * torch.randn_like(latent)
        noise = noise[:, :C // 2] + 1j * noise[:, C // 2:]
    rx = tx * h + noise
    eq = rx / h.clamp(min=1e-3)
    x_hat = self.G(torch.cat((eq.real, eq.imag), dim=1), CSI)
    return x_hat, SNR, h


def deepjscc_rician_forward(self, x):
    """DeepJSCC forward with Rician fading (K = self.K_LOS), E|h|^2 = 1.

    Added because the original dispatch sent 'rician' down the MIMO branch, so
    the DeepJSCC 'Rician' rows in results/channel_rician.csv were MIMO 4x4
    numbers to four decimal places (20.9682 vs 20.9678 at 10 dB). LDSC's own
    Rician rows were correct -- it uses the Fading module -- so only the
    baseline needed re-running. The fading model here is copied from
    Fading(kind='rician') so both models see the same channel.
    """
    K = getattr(self, 'K_LOS', 10.0)
    SNR = torch.rand(x.shape[0], 1) * (self.SNR_high - self.SNR_low) + self.SNR_low
    SNR = SNR.to(x.device)
    with torch.no_grad():
        CSI = SNR
    latent = self.E(x, CSI)
    N, C, H, W = latent.shape
    lc = latent[:, :C // 2] + 1j * latent[:, C // 2:]
    pwr = (lc.abs() ** 2).mean((-3, -2, -1), keepdim=True)
    tx = lc / torch.sqrt(pwr)
    with torch.no_grad():
        re = torch.randn(N, 1, 1, 1, device=x.device) / np.sqrt(2)
        im = torch.randn(N, 1, 1, 1, device=x.device) / np.sqrt(2)
        los = (K / (K + 1.0)) ** 0.5
        sca = (1.0 / (K + 1.0)) ** 0.5
        h = (los + sca * (re + 1j * im)).abs()        # Rician, E|h|^2 = 1
        sigma = 10 ** (-SNR / 20)
        noise = (sigma.view(N, 1, 1, 1) / np.sqrt(2)) * torch.randn_like(latent)
        noise = noise[:, :C // 2] + 1j * noise[:, C // 2:]
    rx = tx * h + noise
    eq = rx / h.clamp(min=1e-3)
    x_hat = self.G(torch.cat((eq.real, eq.imag), dim=1), CSI)
    return x_hat, SNR, h


def deepjscc_mimo_forward(self, x):
    """DeepJSCC forward with Nt x Nr Rayleigh MIMO (MRC), AWGN CSI preserved."""
    SNR = torch.rand(x.shape[0], 1) * (self.SNR_high - self.SNR_low) + self.SNR_low
    SNR = SNR.to(x.device)
    with torch.no_grad():
        CSI = SNR
    latent = self.E(x, CSI)
    N, C, H, W = latent.shape
    lc = latent[:, :C // 2] + 1j * latent[:, C // 2:]
    pwr = (lc.abs() ** 2).mean((-3, -2, -1), keepdim=True)
    tx = lc / torch.sqrt(pwr)
    L = self.MIMO_NT * self.MIMO_NR
    with torch.no_grad():
        g = torch.randn(N, 2 * L, 1, 1, device=x.device) / np.sqrt(2)
        h = g.pow(2).sum(1, keepdim=True).sqrt()       # E[h^2] = L
        sigma = 10 ** (-SNR / 20)
        noise = (sigma.view(N, 1, 1, 1) / np.sqrt(2)) * torch.randn_like(latent)
        noise = noise[:, :C // 2] + 1j * noise[:, C // 2:]
    eq = (tx * h + noise) / h.clamp(min=1e-3)
    x_hat = self.G(torch.cat((eq.real, eq.imag), dim=1), CSI)
    return x_hat, SNR, None


def get_loader(num, batch=8):
    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor()])
    ds = datasets.ImageFolder(root=TEST, transform=t)
    return DataLoader(torch.utils.data.Subset(ds, range(num)), batch_size=batch,
                      shuffle=False, num_workers=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=500)
    ap.add_argument('--batch', type=int, default=1,
                    help='must stay 1 for a per-image protocol: the codec scales '
                         'its noise by mean(z^2) over the whole tensor')
    ap.add_argument('--snrs', default='-5,0,5,10,15,20')
    ap.add_argument('--methods', default='ldsc,deepjscc')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'same_rate_rayleigh.csv'))
    ap.add_argument('--dump-dir', default=None,
                    help='if set, write reconstructions at --dump-snr to '
                         '<dump-dir>/<method>_rayleigh/ for FID')
    ap.add_argument('--dump-snr', type=float, default=10.0)
    ap.add_argument('--channel', default='rayleigh',
                    choices=['awgn', 'rayleigh', 'rician', 'mimo2x2', 'mimo4x4'],
                    help='siso rayleigh, or Nt x Nr MIMO with MMSE')
    ap.add_argument('--channel-label', default=None)
    args = ap.parse_args()
    snrs = [float(s) for s in args.snrs.split(',')]
    methods = [m.strip() for m in args.methods.split(',')]

    import lpips
    lpm = lpips.LPIPS(net='alex').to(args.device).eval()
    from DISTS_pytorch import DISTS
    dsm = DISTS().to(args.device).eval()
    clip = get_clip(args.device)
    dl = get_loader(args.num, args.batch)

    def metrics(x01, y01):
        a11, b11 = x01 * 2 - 1, y01 * 2 - 1
        with torch.no_grad():
            return dict(psnr=compute_psnr(a11, b11), ssim=compute_ssim(a11, b11),
                        lpips=float(lpm(a11, b11).mean()),
                        dists=float(dsm(x01, y01, batch_average=True)),
                        clip=float((clip.encode_for_verification(a11) *
                                    clip.encode_for_verification(b11)).sum(-1).mean()))

    rows = []
    for name in methods:
        if name == 'ldsc':
            ev = VAEEvaluator(LDSC_CKPT,
                              yaml.safe_load(open(LDSC_CFG, encoding='utf-8')),
                              device=args.device, joint_ckpt=LDSC_JOINT)
            # The codec's power normaliser is a BatchNorm with
            # track_running_stats=False, so eval() alone does not stop it from
            # normalising by the batch. Freeze it on the calibration statistics
            # and pin the transmit power, exactly as the main 200-image pass does;
            # without both, every row here is offset from Table IV.
            from power_norm_fix import freeze_power_norm, fix_transmit_power
            freeze_power_norm(ev.jscc, OURS_STATS, verbose=True)
            ps = fix_transmit_power(ev.jscc, verbose=True)
            ev.jscc.eval(); ev.vae.vae.eval(); ev.model.eval()
            if args.channel in ('awgn', 'rayleigh', 'rician'):
                ev.jscc.jscc.channel = Fading(args.channel, power=ps).to(args.device)
            else:
                n = 2 if args.channel == 'mimo2x2' else 4
                ev.jscc.jscc.channel = MIMO(n, n, power=ps).to(args.device)
        elif name == 'deepjscc':
            from model.deepjscc_cnn import DeepJSCC
            import types
            m = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384, n_downsample=5,
                         norm='batch', init_type='normal', init_gain=0.02, C_channel=2,
                         output_nc=3, n_blocks_E=4, n_blocks_D=4, SNR_low=0, SNR_high=14,
                         loss_type='MSE', channel='AWGN')
            ck = torch.load(DJS_CKPT, map_location='cpu', weights_only=False)
            m.load_state_dict(ck['state_dict']); m.to(args.device).eval()
            if args.channel == 'awgn':
                pass                      # stock AWGN forward; nothing to swap
            elif args.channel == 'rayleigh':
                m.forward = types.MethodType(deepjscc_rayleigh_forward, m)
            elif args.channel == 'rician':
                # BUG FIX: 'rician' used to fall through to the MIMO branch below,
                # so these rows were silently MIMO 4x4 (identical to 4 decimals).
                m.K_LOS = 10.0
                m.forward = types.MethodType(deepjscc_rician_forward, m)
            elif args.channel in ('mimo2x2', 'mimo4x4'):
                m.MIMO_NT = m.MIMO_NR = 2 if args.channel == 'mimo2x2' else 4
                m.forward = types.MethodType(deepjscc_mimo_forward, m)
            else:
                raise SystemExit('no DeepJSCC forward for channel %r' % args.channel)
        else:
            continue

        _dd = None
        for snr in snrs:
            if args.dump_dir and abs(snr - args.dump_snr) < 1e-6:
                _dd = os.path.join(args.dump_dir, '%s_rayleigh' % name)
                os.makedirs(_dd, exist_ok=True)
            _di = 0
            acc = []
            with torch.no_grad():
                for x01, _ in dl:
                    x01 = x01.to(args.device)
                    if name == 'ldsc':
                        s = torch.full((x01.shape[0],), snr, device=args.device)
                        x11 = x01 * 2 - 1
                        z0 = ev.vae.encode(x11)
                        zh = ev.jscc(z0, s)
                        zr = ev.reconstruct_latent(zh, s, steps=1)
                        y01 = (ev.vae.decode(zr).clamp(-1, 1) + 1) / 2
                    else:
                        m.SNR_low = snr; m.SNR_high = snr
                        y01, _, _ = m(x01)
                        y01 = y01.clamp(0, 1)
                    acc.append(metrics(x01, y01))
                    if _dd is not None:
                        # same [0,1] uint8 PNG domain as results/fid/real
                        for j in range(y01.size(0)):
                            a = (y01[j].permute(1, 2, 0).float().cpu().numpy() * 255 + 0.5)
                            Image.fromarray(a.astype(np.uint8)).save(
                                os.path.join(_dd, '%05d.png' % _di))
                            _di += 1
            v = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
            rows.append([name, args.channel_label or args.channel, snr] + [v[k] for k in
                        ('psnr', 'ssim', 'lpips', 'dists', 'clip')])
            print('%-9s rayleigh SNR=%+5.1f  PSNR=%6.2f SSIM=%.4f LPIPS=%.4f DISTS=%.4f CLIP=%.4f'
                  % (name, snr, v['psnr'], v['ssim'], v['lpips'], v['dists'], v['clip']),
                  flush=True)
        if name == 'ldsc':
            del ev
        else:
            del m
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['method', 'channel', 'snr_db', 'psnr', 'ssim', 'lpips', 'dists', 'clip'])
        for r in rows:
            w.writerow([r[0], r[1], r[2]] + ['%.4f' % x for x in r[3:]])
    print('\nsaved -> %s' % args.out)
    print('NOTE: zero-shot Rayleigh for BOTH models. No rate-matched Rayleigh-trained')
    print('      DeepJSCC exists, so this is not a trained-vs-trained comparison.')


if __name__ == '__main__':
    main()

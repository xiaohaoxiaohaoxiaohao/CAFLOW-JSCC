"""Generate reconstructions at four channel rates, for the extra metrics.

The rate-distortion sweep (scripts/eval_rd_sweep.py) scores PSNR / SSIM /
LPIPS / DISTS / CLIP and keeps no pixels, so DreamSim, task-consistency mIoU
and reconstruction FID cannot be recovered for the other three rates. This
script re-runs the same four systems at the same four rates and writes every
reconstruction as a 256x256 uint8 PNG, which is all three of those metrics
need.

Protocol is the one already fixed by the manuscript:
  * test set   : splits/celeba_hq_256/test, ImageFolder sorted order, first --num
  * channel    : AWGN at --snr, per system, inside the system
  * ours       : frozen transmit power (freeze_power_norm + fix_transmit_power),
                 batch = 1 -- the released normaliser is batch dependent
  * each rate  : its own checkpoint, never truncation of the 128-symbol model

Output:
    results/fid_cbr/recon/<system>_k<K>/<idx>.png

Then:
    python scripts/eval_cbr_extra_metrics.py --num 500        # DreamSim + LPIPS + DISTS
    python scripts/fid_compute.py --fid-dir results/fid_cbr \\
        --methods deepjscc_k128,... --snr 10                  # rFID

Usage:
    python scripts/gen_cbr_recon.py --num 500 --snr 10
    python scripts/gen_cbr_recon.py --num 8 --rates 128 --systems ours   # smoke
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
import yaml
from PIL import Image
from torchvision import datasets, transforms

ROOT = ROOT
# vae_wrapper sets HF_HOME with setdefault, which is a no-op when the shell
# exports an empty HF_HOME -- so pin it before anything imports diffusers.
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'baselines/DiffJSCC-main'))

from eval_rd_sweep import ours_paths, deepjscc_ckpt, swin_ckpt, build_swin  # noqa: E402
from eval_vae import VAEEvaluator                                            # noqa: E402
from power_norm_fix import freeze_power_norm, fix_transmit_power             # noqa: E402

CORPORA = {
    'celeba': dict(test=os.path.join(DATA, 'splits/celeba_hq_256/test'),
                   outroot=os.path.join(ROOT, 'results', 'fid_cbr', 'recon')),
    'afhq': dict(test=os.path.join(DATA, 'splits/afhq_256/test'),
                 outroot=os.path.join(ROOT, 'results', 'fid_cbr_afhq', 'recon')),
}
TEST = CORPORA['celeba']['test']
OUTROOT = CORPORA['celeba']['outroot']


def save_png(y01, path):
    """y01: [1,3,H,W] tensor in [0,1] -> uint8 PNG."""
    a = (y01.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(a).save(path)


def deepjscc_perc_ckpt(K, corpus='celeba'):
    """Perception-tuned DeepJSCC front end at rate K.

    The rate sweep of Fig. 5 scores the strongest perceptual baseline at every
    rate as well as the MSE one, so that a reviewer cannot ask why the closest
    comparator is missing from the plot above 1/3072.
    """
    if corpus == 'afhq':
        stem = ('checkpoints_deepjscc_perc_afhq' if K == 128
                else 'checkpoints_deepjscc_perc_afhq_k%d' % K)
    else:
        stem = ('checkpoints_deepjscc_perc' if K == 128
                else 'checkpoints_deepjscc_perc_k%d' % K)
    p = os.path.join(ROOT, stem, 'deepjscc_perc.pt')
    return p if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=500)
    ap.add_argument('--snr', type=float, default=10.0)
    ap.add_argument('--rates', default='128,256,512,1024')
    ap.add_argument('--systems', default='ours,deepjscc,diffjscc,swin')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--resume', action='store_true',
                    help='keep PNGs already on disk and generate only what is missing')
    ap.add_argument('--corpus', default='celeba', choices=sorted(CORPORA))
    ap.add_argument('--test-dir', default=None)
    ap.add_argument('--outroot', default=None)
    args = ap.parse_args()
    dev = args.device
    test_dir = args.test_dir or CORPORA[args.corpus]['test']
    outroot = args.outroot or CORPORA[args.corpus]['outroot']
    rates = [int(s) for s in args.rates.split(',')]
    want = {s.strip() for s in args.systems.split(',')}
    snr = args.snr

    from model.deepjscc_cnn import DeepJSCC
    from model.cldm import ControlLDM
    from inference_cldm import process

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=test_dir, transform=t)
    dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, range(args.num)),
                                     batch_size=1, shuffle=False, num_workers=0)

    # DiffJSCC post-processor, loaded once and re-conditioned per image.
    ldm = None
    guard = None
    if 'diffjscc' in want:
        ldm = ControlLDM.from_pretrained(
            os.path.join(ROOT, 'baselines/DiffJSCC-main/checkpoint'))
        ldm.eval().to(dev)

        class Guard(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.ctrl, self.snr = None, 10.0

            def forward(self, z):
                return (self.ctrl.to(z.device, z.dtype),
                        torch.full((z.shape[0], 1), self.snr, device=z.device), None)

        guard = Guard()
        ldm.preprocess_model = guard

    missing = []
    for K in rates:
        # ---------------------------------------------------------- build
        ev = None
        p = ours_paths(K, args.corpus)
        if 'ours' in want:
            if all(os.path.exists(p[k]) for k in ('ckpt', 'joint', 'stats')):
                ev = VAEEvaluator(p['ckpt'],
                                  yaml.safe_load(open(p['cfg'], encoding='utf-8')),
                                  device=dev, joint_ckpt=p['joint'])
                freeze_power_norm(ev.jscc, p['stats'], verbose=False)
                fix_transmit_power(ev.jscc, verbose=False)
                ev.jscc.eval(); ev.vae.vae.eval(); ev.model.eval()
            else:
                missing.append('ours_k%d' % K)

        dj_ck = deepjscc_ckpt(K, args.corpus) if 'deepjscc' in want else None
        if 'deepjscc' in want and not dj_ck:
            missing.append('deepjscc_k%d' % K)
        dj = None
        if dj_ck:
            dj = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384,
                          n_downsample=5, norm='batch', init_type='normal',
                          init_gain=0.02, C_channel=K // 64, output_nc=3,
                          n_blocks_E=4, n_blocks_D=4, SNR_low=snr, SNR_high=snr,
                          loss_type='MSE', channel='AWGN')
            dj.load_state_dict(torch.load(dj_ck, map_location='cpu',
                                          weights_only=False)['state_dict'])
            dj = dj.to(dev).eval()

        dp_ck = (deepjscc_perc_ckpt(K, args.corpus)
                 if 'deepjscc_perc' in want else None)
        if 'deepjscc_perc' in want and not dp_ck:
            missing.append('deepjscc_perc_k%d' % K)
        dp = None
        if dp_ck:
            dp = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384,
                          n_downsample=5, norm='batch', init_type='normal',
                          init_gain=0.02, C_channel=K // 64, output_nc=3,
                          n_blocks_E=4, n_blocks_D=4, SNR_low=snr, SNR_high=snr,
                          loss_type='MSE', channel='AWGN')
            dp.load_state_dict(torch.load(dp_ck, map_location='cpu',
                                          weights_only=False)['state_dict'])
            dp = dp.to(dev).eval()

        sw = None
        if 'swin' in want:
            sw_ck = swin_ckpt(K, args.corpus)
            if sw_ck:
                sw = build_swin(sw_ck, K // 64, dev)
            else:
                missing.append('swin_k%d' % K)

        dirs = {}
        for name, obj in (('ours', ev), ('deepjscc', dj), ('deepjscc_perc', dp),
                          ('swin', sw)):
            if obj is not None:
                d = os.path.join(outroot, '%s_k%d' % (name, K))
                os.makedirs(d, exist_ok=True)
                dirs[name] = d
        if ldm is not None and ('deepjscc' in dirs):
            d = os.path.join(outroot, 'diffjscc_k%d' % K)
            os.makedirs(d, exist_ok=True)
            dirs['diffjscc'] = d

        print('K=%d  systems: %s' % (K, sorted(dirs)), flush=True)

        def need(name, nb):
            """True when this system still owes image nb."""
            if name not in dirs:
                return False
            if not args.resume:
                return True
            return not os.path.exists(os.path.join(dirs[name], '%05d.png' % nb))

        # ---------------------------------------------------------- generate
        with torch.no_grad():
            for nb, (x01, _) in enumerate(dl):
                want_ours = need('ours', nb)
                want_dj = need('deepjscc', nb)
                want_dp = need('deepjscc_perc', nb)
                want_diff = need('diffjscc', nb)
                want_sw = need('swin', nb)
                if not (want_ours or want_dj or want_dp or want_diff or want_sw):
                    continue
                x = x01.to(dev)
                front = None

                if want_ours:
                    z0 = ev.vae.encode(x)
                    zh = ev.jscc(z0, torch.full((1,), snr, device=dev))
                    zr = ev.reconstruct_latent(zh, snr, steps=1)
                    y = (ev.vae.decode(zr).clamp(-1, 1) + 1) / 2
                    save_png(y, os.path.join(dirs['ours'], '%05d.png' % nb))

                # DiffJSCC is conditioned on the DeepJSCC front end, so the
                # forward has to run even when that PNG is already on disk.
                if want_dj or want_diff:
                    front = dj((x + 1) / 2)[0].clamp(0, 1)
                    if want_dj:
                        save_png(front, os.path.join(dirs['deepjscc'], '%05d.png' % nb))

                if want_dp:
                    save_png(dp(((x01 + 1) / 2).to(dev))[0].clamp(0, 1),
                             os.path.join(dirs['deepjscc_perc'], '%05d.png' % nb))

                if want_diff:
                    ctrl = torch.nn.functional.interpolate(
                        front.to(dev), size=(512, 512),
                        mode='bilinear', align_corners=False).clamp(0, 1)
                    guard.snr, guard.ctrl = snr, ctrl
                    inp = (ctrl[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    preds, _, _ = process(ldm, [inp], steps=50, strength=1.0,
                                          color_fix_type='wavelet', cond_fn=None)
                    ref = torch.from_numpy(preds[0]).permute(2, 0, 1).float().to(dev) / 255
                    ref256 = torch.nn.functional.interpolate(
                        ref.unsqueeze(0), size=(256, 256), mode='bilinear',
                        align_corners=False)
                    save_png(ref256, os.path.join(dirs['diffjscc'], '%05d.png' % nb))

                if want_sw:
                    # SwinJSCC was trained on [0,1] pixels; x01 is the
                    # normalised [-1,1] tensor the other branches need, so it
                    # has to be rescaled here. Passing it straight through
                    # yields near-random reconstructions (PSNR ~10 dB) that
                    # look plausible as a curve and are completely wrong.
                    out = sw(((x01 + 1) / 2).to(dev), given_SNR=snr,
                             given_rate=K // 64)
                    y = out[0] if isinstance(out, tuple) else out
                    save_png(y.unsqueeze(0) if y.dim() == 3 else y,
                             os.path.join(dirs['swin'], '%05d.png' % nb))

                if (nb + 1) % 50 == 0:
                    print('    K=%d  %d/%d' % (K, nb + 1, args.num), flush=True)

        del ev, dj, dp, sw
        torch.cuda.empty_cache()

    if missing:
        print('MISSING (not generated):', ', '.join(missing))
    print('done ->', outroot)


if __name__ == '__main__':
    main()

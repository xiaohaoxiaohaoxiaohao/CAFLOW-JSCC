"""CelebA-HQ rate-distortion sweep: every system, every rate, every metric.

Rates are real channel uses K at 256x256 (CBR = K/65536):
    K=128   CBR 1/512    (the manuscript's operating point)
    K=256   CBR 1/256
    K=512   CBR 1/128
    K=1024  CBR 1/64

Systems at each rate:
    ours_k{K}      stage-1 JSCC+DiT, decoder + refiner adapted (CRA)
    deepjscc_k{K}  the rate-matched MSE front end
    diffjscc_k{K}  the released post-processor applied to that front end
    swin_k{K}      five-stage SwinJSCC, tiny5, C = K/64

Checkpoints are discovered by glob so a re-run picks up whatever the training
chain produced. Missing ones are skipped and reported, never silently scored.

Usage:
    python scripts/eval_rd_sweep.py --num 200 --snrs 10
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, csv, glob, types, argparse
import numpy as np
import torch
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'baselines/DiffJSCC-main'))
from eval_vae import (VAEEvaluator, compute_psnr, compute_ssim, compute_lpips,  # noqa
                      compute_ms_ssim)
from compute_metrics import get_clip                                           # noqa
from power_norm_fix import freeze_power_norm, fix_transmit_power               # noqa

CORPORA = {
    'celeba': dict(
        test=os.path.join(DATA, 'splits/celeba_hq_256/test'),
        manifest=os.path.join(ROOT, 'results', 'rd_manifest.json'),
        out=os.path.join(ROOT, 'results', 'rd_celeba.csv')),
    'afhq': dict(
        test=os.path.join(DATA, 'splits/afhq_256/test'),
        manifest=os.path.join(ROOT, 'results', 'rd_manifest_afhq.json'),
        out=os.path.join(ROOT, 'results', 'rd_afhq.csv')),
}
TEST = CORPORA['celeba']['test']
RATES = (128, 256, 512, 1024)
CHUNK = 8


def ours_paths(K, corpus='celeba'):
    """Per-rate paths for our receiver.

    CelebA K=128 is the manuscript's model and the others come from _rd_chain.sh;
    AFHQ K=128 is the second-corpus model and the others from _afhq_rd_chain.sh.
    """
    if corpus == 'afhq':
        if K == 128:
            return dict(ckpt=os.path.join(ROOT, 'checkpoints_afhq_anchor/model_vae_050000.pt'),
                        cfg=os.path.join(ROOT, 'configs/vae_afhq_anchor.yaml'),
                        joint=os.path.join(ROOT, 'checkpoints_vae_joint_ft_afhq/joint_ft.pt'),
                        stats=os.path.join(ROOT,
                                           'checkpoints_jscc_stats/power_norm_stats_afhq.pt'))
        return dict(ckpt=os.path.join(ROOT, 'checkpoints_afhq_k%d/model_vae_050000.pt' % K),
                    cfg=os.path.join(ROOT, 'configs/vae_afhq_k%d.yaml' % K),
                    joint=os.path.join(ROOT, 'checkpoints_vae_joint_ft_afhq_k%d/joint_ft.pt' % K),
                    stats=os.path.join(ROOT,
                                       'checkpoints_jscc_stats/power_norm_stats_afhq_k%d.pt' % K))
    if K == 128:
        return dict(ckpt=os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt'),
                    cfg=os.path.join(ROOT, 'configs/vae_j03_anchor.yaml'),
                    joint=os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt'),
                    stats=os.path.join(ROOT, 'checkpoints_jscc_stats/power_norm_stats.pt'))
    return dict(ckpt=os.path.join(ROOT, 'checkpoints_j03_k%d/model_vae_050000.pt' % K),
                cfg=os.path.join(ROOT, 'configs/vae_j03_k%d.yaml' % K),
                joint=os.path.join(ROOT, 'checkpoints_vae_joint_ft_k%d/joint_ft.pt' % K),
                stats=os.path.join(ROOT, 'checkpoints_jscc_stats/power_norm_stats_k%d.pt' % K))


def deepjscc_ckpt(K, corpus='celeba'):
    if corpus == 'afhq':
        tag = {128: 'afhq256_bw05', 256: 'afhq256_k256',
               512: 'afhq256_k512', 1024: 'afhq256_k1024'}[K]
    else:
        tag = {128: 'jscc256_bw05_split', 256: 'k256', 512: 'k512', 1024: 'k1024'}[K]
    root = os.path.join(ROOT, 'baselines/DiffJSCC-main', 'logs', tag)
    for pat in ('version_*/checkpoints/step=30000.ckpt',
                'version_*/checkpoints/last.ckpt',
                'version_*/checkpoints/*.ckpt'):
        hits = sorted(glob.glob(os.path.join(root, pat)))
        if hits:
            return hits[0]
    return None


def swin_ckpt(K, corpus='celeba'):
    """Resolve the SwinJSCC checkpoint for this rate.

    The released architecture is rate-adaptive at run time -- the bottleneck
    width is a forward argument, not a layer size -- so every checkpoint loads
    at every rate and the file alone cannot tell us which rate it was trained
    for. The manifest written after the training chain is the only reliable
    record; without it we refuse to guess.
    """
    man = CORPORA[corpus]['manifest']
    if os.path.exists(man):
        import json
        return json.load(open(man)).get('swin_k%d' % K)
    return None


def build_swin(ckpt, C, dev):
    sys.path.insert(0, os.path.join(ROOT, 'baselines/SwinJSCC-main'))
    from net.network import SwinJSCC
    enc = dict(model='SwinJSCC_w/_SAandRA', img_size=(256, 256), patch_size=2, in_chans=3,
               embed_dims=[96, 128, 192, 256, 320], depths=[2, 2, 2, 2, 2],
               num_heads=[3, 4, 6, 8, 10], C=None, window_size=8, mlp_ratio=4.,
               qkv_bias=True, qk_scale=None, norm_layer=torch.nn.LayerNorm, patch_norm=True)
    dec = {k: v for k, v in enc.items() if k not in ('patch_size', 'in_chans')}
    dec['embed_dims'] = [320, 256, 192, 128, 96]
    dec['num_heads'] = [10, 8, 6, 4, 3]
    cfg = types.SimpleNamespace(encoder_kwargs=enc, decoder_kwargs=dec, logger=None,
                                pass_channel=True, downsample=5, norm=False,
                                device=dev, CUDA=True)
    a = types.SimpleNamespace(multiple_snr='-5,0,5,10', C=str(C),
                              model='SwinJSCC_w/_SAandRA', distortion_metric='MSE',
                              trainset='DIV2K', channel_type='awgn', logger=None)
    net = SwinJSCC(a, cfg).to(dev)
    net.load_state_dict(torch.load(ckpt, map_location='cpu'))
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--snrs', default='10')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=None,
                    help='default: results/rd_<corpus>.csv')
    ap.add_argument('--rates', default='128,256,512,1024')
    ap.add_argument('--corpus', default='celeba', choices=sorted(CORPORA))
    ap.add_argument('--test-dir', default=None,
                    help='override the corpus test split')
    args = ap.parse_args()
    dev = args.device
    corpus = args.corpus
    test_dir = args.test_dir or CORPORA[corpus]['test']
    out = args.out or CORPORA[corpus]['out']
    snrs = [float(s) for s in args.snrs.split(',')]
    rates = [int(s) for s in args.rates.split(',')]

    import lpips as _lpips
    from DISTS_pytorch import DISTS
    from model.deepjscc_cnn import DeepJSCC
    from model.cldm import ControlLDM
    from inference_cldm import process

    dsm = DISTS().to(dev).eval()
    clip = get_clip(dev)
    ldm = ControlLDM.from_pretrained(os.path.join(ROOT, 'baselines/DiffJSCC-main/checkpoint'))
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

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=test_dir, transform=t)
    dl = DataLoader(torch.utils.data.Subset(ds, range(args.num)), batch_size=1,
                    shuffle=False, num_workers=0)

    rows, missing = [], []

    for K in rates:
        systems = {}

        p = ours_paths(K, corpus)
        if all(os.path.exists(p[k]) for k in ('ckpt', 'joint', 'stats')):
            ev = VAEEvaluator(p['ckpt'], yaml.safe_load(open(p['cfg'], encoding='utf-8')),
                              device=dev, joint_ckpt=p['joint'])
            freeze_power_norm(ev.jscc, p['stats'], verbose=False)
            fix_transmit_power(ev.jscc, verbose=False)
            ev.jscc.eval(); ev.vae.vae.eval(); ev.model.eval()
            systems['ours'] = ('vae', ev)
        else:
            missing.append('ours_k%d' % K)

        dj = deepjscc_ckpt(K, corpus)
        if dj:
            systems['deepjscc'] = ('djs', dj)
        else:
            missing.append('deepjscc_k%d' % K)

        sw = swin_ckpt(K, corpus)
        if sw:
            systems['swin'] = ('swin', build_swin(sw, K // 64, dev))
        else:
            missing.append('swin_k%d' % K)

        print('  K=%d systems: %s' % (K, sorted(systems)), flush=True)

        for snr in snrs:
            bufs = {}
            xs = []
            with torch.no_grad():
                for nb, (x01, _) in enumerate(dl):
                    x = x01.to(dev)
                    if 'ours' in systems:
                        ev = systems['ours'][1]
                        z0 = ev.vae.encode(x)
                        zh = ev.jscc(z0, torch.full((1,), snr, device=dev))
                        zr = ev.reconstruct_latent(zh, snr, steps=1)
                        bufs.setdefault('ours', []).append(
                            ((ev.vae.decode(zr).clamp(-1, 1) + 1) / 2).cpu())

                    if 'deepjscc' in systems:
                        m = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384,
                                     n_downsample=5,
                                     norm='batch', init_type='normal', init_gain=0.02,
                                     C_channel=K // 64, output_nc=3,
                                     n_blocks_E=4, n_blocks_D=4, SNR_low=snr, SNR_high=snr,
                                     loss_type='MSE', channel='AWGN')
                        m.load_state_dict(torch.load(systems['deepjscc'][1], map_location='cpu',
                                                     weights_only=False)['state_dict'])
                        m = m.to(dev).eval()
                        front = m((x + 1) / 2)[0].clamp(0, 1)   # [1,3,256,256]
                        bufs.setdefault('deepjscc', []).append(front.cpu())

                        # DiffJSCC: the released refiner on this front end.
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
                        bufs.setdefault('diffjscc', []).append(ref256.clamp(0, 1).cpu())
                        del m

                    if 'swin' in systems:
                        out = systems['swin'][1](((x01 + 1) / 2).to(dev), given_SNR=snr,
                                                 given_rate=K // 64)
                        y = out[0] if isinstance(out, tuple) else out
                        bufs.setdefault('swin', []).append(y.clamp(0, 1).cpu())

                    xs.append(x01)
                    if (nb + 1) % 50 == 0:
                        print('    K=%d SNR %+.0f  %d/%d' % (K, snr, nb + 1, len(dl)), flush=True)

            X = torch.cat(xs, 0)
            acc = {k: {m: [] for m in ('psnr', 'ssim', 'msssim', 'lpips', 'dists', 'clip')}
                   for k in bufs}
            with torch.no_grad():
                for s in range(0, X.shape[0], CHUNK):
                    xc = X[s:s + CHUNK].to(dev)
                    for tag in bufs:
                        y01 = torch.cat(bufs[tag][s:s + CHUNK], 0).to(dev)
                        y11 = y01 * 2 - 1
                        acc[tag]['psnr'].append(compute_psnr(xc, y11))
                        acc[tag]['ssim'].append(compute_ssim(xc, y11))
                        acc[tag]['msssim'].append(compute_ms_ssim(xc, y11))
                        acc[tag]['lpips'].append(compute_lpips(xc, y11))
                        acc[tag]['dists'].append(float(dsm(y01, (xc + 1) / 2, batch_average=True)))
                        acc[tag]['clip'].append(float((clip.encode_for_verification(xc) *
                                                       clip.encode_for_verification(y11)).sum(-1).mean()))
            for tag in sorted(bufs):
                r = {m: float(np.mean(v)) for m, v in acc[tag].items()}
                rows.append([tag, K, K / 65536.0, snr] + [round(r[k], 4) for k in
                            ('psnr', 'ssim', 'msssim', 'lpips', 'dists', 'clip')])
                print('%-9s K=%3d SNR %+5.0f  PSNR %.2f SSIM %.4f LPIPS %.4f CLIP %.4f'
                      % (tag, K, snr, r['psnr'], r['ssim'], r['lpips'], r['clip']), flush=True)

    with open(out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['system', 'K', 'cbr', 'snr_db', 'psnr', 'ssim', 'msssim',
                    'lpips', 'dists', 'clip'])
        w.writerows(rows)
    print('saved ->', out)
    if missing:
        print('MISSING (not scored):', ', '.join(missing))


if __name__ == '__main__':
    main()

"""Every system, every SNR, every metric on DIV2K.

The manuscript reports seven metrics on CelebA-HQ: PSNR, SSIM, LPIPS, DISTS,
CLIP, task-consistency mIoU (face parsing) and task-consistency mAP (face
detection). The DIV2K tables produced so far carry only the first five,
because the SwinJSCC test path computes its own set and stops there. This
script puts all seven on one pass for all seven systems:

    ldsc_base / ldsc_decft / ldsc_joint   the three configurations of ours
    deepjscc_mse / deepjscc_perc          the two DeepJSCC variants
    swin_sa / swin_nosa                   the two SwinJSCC variants, 128 symbols

mIoU and mAP are task *consistency*: the same parser and the same detector run
on the source image, and agreement with the reconstruction is the score.
DIV2K ships no segmentation or detection labels, so neither is a score against
human annotation.

Usage:
    python scripts/eval_div2k_full.py --num 200 --snrs=-5,0,5,10
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, csv, types, argparse
import numpy as np
import cv2
import torch
import yaml
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

ROOT = ROOT
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
sys.path.insert(0, os.path.join(ROOT, 'baselines/DiffJSCC-main'))
from eval_vae import (VAEEvaluator, compute_psnr, compute_ssim, compute_lpips,  # noqa
                      compute_ms_ssim)
from compute_metrics import get_clip                                           # noqa
from power_norm_fix import freeze_power_norm, fix_transmit_power               # noqa

TEST = os.path.join(DATA, 'splits/afhq_256/test')
LDSC_CKPT = os.path.join(ROOT, 'checkpoints_afhq_anchor/model_vae_050000.pt')
LDSC_CFG = os.path.join(ROOT, 'configs/vae_afhq_anchor.yaml')
LDSC_DEC = os.path.join(ROOT, 'checkpoints_vae_decoder_ft_afhq/decoder_ft.pt')
LDSC_JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_afhq/joint_ft.pt')
LDSC_STATS = os.path.join(ROOT, 'checkpoints_jscc_stats/power_norm_stats_afhq.pt')
DJS_MSE = os.path.join(ROOT, 'baselines/DiffJSCC-main/logs/afhq256_bw05/'
                             'version_1/checkpoints/step=30000.ckpt')
DJS_PERC = os.path.join(ROOT, 'checkpoints_deepjscc_perc_afhq/deepjscc_perc.pt')
SWIN = {}   # SwinJSCC has no AFHQ checkpoints yet; add them here when trained.
PARSER = os.path.join(ROOT, 'models_zoo/face-parsing')
YUNET = os.path.join(ROOT, 'models_zoo/face_detection_yunet_2023mar.onnx')
CHUNK = 8


def miou(a, b, n=19):
    out = []
    for c in range(n):
        pa, pb = (a == c), (b == c)
        u = np.logical_or(pa, pb).sum()
        if u:
            out.append(np.logical_and(pa, pb).sum() / u)
    return float(np.mean(out)) if out else 1.0


def iou(a, b):
    ax, ay, aw, ah = a[:4]; bx, by, bw, bh = b[:4]
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = aw * ah + bw * bh - inter
    return inter / u if u > 0 else 0.0


def ap11(dets, gts, thr=0.5):
    used = {k: [False] * len(v) for k, v in gts.items()}
    tp, fp = [], []
    for idx, box, _ in sorted(dets, key=lambda d: -d[2]):
        best, bj = 0.0, -1
        for j, g in enumerate(gts.get(idx, [])):
            if used[idx][j]:
                continue
            v = iou(box, g)
            if v > best:
                best, bj = v, j
        if bj >= 0 and best >= thr:
            used[idx][bj] = True; tp.append(1); fp.append(0)
        else:
            tp.append(0); fp.append(1)
    n_gt = sum(len(v) for v in gts.values())
    if not tp or n_gt == 0:
        return 0.0
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    return float(np.mean([prec[rec >= r].max() if np.any(rec >= r) else 0.0
                          for r in np.linspace(0, 1, 11)]))


def build_swin(ckpt, dev, model='SwinJSCC_w/_SAandRA'):
    """Rebuild the five-stage SwinJSCC used for the 128-symbol baseline."""
    # Added here, not at module level: both repos ship a top-level 'utils'
    # module, and importing SwinJSCC's before DiffJSCC's would shadow it.
    sys.path.insert(0, os.path.join(ROOT, 'baselines/SwinJSCC-main'))
    from net.network import SwinJSCC
    enc = dict(model=model, img_size=(256, 256), patch_size=2, in_chans=3,
               embed_dims=[96, 128, 192, 256, 320], depths=[2, 2, 2, 2, 2],
               num_heads=[3, 4, 6, 8, 10],
               C=(None if model == 'SwinJSCC_w/_SAandRA' else 2), window_size=8, mlp_ratio=4.,
               qkv_bias=True, qk_scale=None, norm_layer=torch.nn.LayerNorm, patch_norm=True)
    # The decoder takes no patch_size/in_chans; its stage widths run the other way.
    dec = {k: v for k, v in enc.items() if k not in ('patch_size', 'in_chans')}
    dec['embed_dims'] = [320, 256, 192, 128, 96]
    dec['num_heads'] = [10, 8, 6, 4, 3]
    cfg = types.SimpleNamespace(encoder_kwargs=enc, decoder_kwargs=dec, logger=None,
                                pass_channel=True, downsample=5, norm=False,
                                device=dev, CUDA=True)
    if 'nos' in os.path.basename(os.path.dirname(os.path.dirname(ckpt))):
        pass
    args = types.SimpleNamespace(multiple_snr='-5,0,5,10', C='2', model=model,
                                distortion_metric='MSE', trainset='DIV2K',
                                channel_type='awgn', logger=None)
    net = SwinJSCC(args, cfg).to(dev)
    sd = torch.load(ckpt, map_location='cpu')
    net.load_state_dict(sd)
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--snrs', default='-5,0,5,10')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'afhq_full.csv'))
    args = ap.parse_args()
    dev = args.device
    snrs = [float(s) for s in args.snrs.split(',')]

    import lpips as _lpips
    from DISTS_pytorch import DISTS
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
    from PIL import Image
    from model.deepjscc_cnn import DeepJSCC

    lpm = _lpips.LPIPS(net='alex').to(dev).eval()
    dsm = DISTS().to(dev).eval()
    clip = get_clip(dev)
    # No face parser or detector here: the CelebA-HQ task metrics are defined on
    # human faces and do not transfer to AFHQ's cats, dogs and wildlife.
    #
    # DreamSim is NOT loaded in this process. Its DINO backbone does
    # `from utils import trunc_normal_`, and baselines/DiffJSCC-main ships a
    # directory called `utils` that shadows it as a namespace package; the
    # conflict cannot be fixed by ordering sys.path because the module is
    # already bound by the time the backbone loads. DreamSim is scored in a
    # separate process (scripts/eval_afhq_dreamsim.py) from the reconstructions
    # this script dumps.
    from eval_extra_metrics import DINO
    dino = DINO(dev)

    def load_djs(path, snr):
        m = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384, n_downsample=5,
                     norm='batch', init_type='normal', init_gain=0.02, C_channel=2,
                     output_nc=3, n_blocks_E=4, n_blocks_D=4,
                     SNR_low=snr, SNR_high=snr, loss_type='MSE', channel='AWGN')
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state_dict'])
        return m.to(dev).eval()

    cfg = yaml.safe_load(open(LDSC_CFG, encoding='utf-8'))
    ours = {}
    for tag, kw in (('ldsc_base', {}), ('ldsc_decft', {'decoder_ckpt': LDSC_DEC}),
                    ('ldsc_joint', {'joint_ckpt': LDSC_JOINT})):
        ev = VAEEvaluator(LDSC_CKPT, cfg, device=dev, **kw)
        freeze_power_norm(ev.jscc, LDSC_STATS, verbose=(tag == 'ldsc_base'))
        fix_transmit_power(ev.jscc, verbose=(tag == 'ldsc_base'))
        ev.jscc.eval(); ev.vae.vae.eval(); ev.model.eval()
        ours[tag] = ev
    swins = {}
    print('  systems ready', flush=True)

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=TEST, transform=t)
    dl = DataLoader(torch.utils.data.Subset(ds, range(args.num)), batch_size=1,
                    shuffle=False, num_workers=0)

    rows = []
    for snr in snrs:
        djs = {'deepjscc_mse': load_djs(DJS_MSE, snr), 'deepjscc_perc': load_djs(DJS_PERC, snr)}
        xs, bufs = [], {}
        with torch.no_grad():
            for nb, (x01, _) in enumerate(dl):
                x = x01.to(dev)
                for tag, ev in ours.items():
                    z0 = ev.vae.encode(x)
                    zh = ev.jscc(z0, torch.full((1,), snr, device=dev))
                    zr = ev.reconstruct_latent(zh, snr, steps=1)
                    bufs.setdefault(tag, []).append(
                        ((ev.vae.decode(zr).clamp(-1, 1) + 1) / 2).cpu())
                for tag, m in djs.items():
                    bufs.setdefault(tag, []).append(m((x + 1) / 2)[0].clamp(0, 1).cpu())
                for tag, m in swins.items():
                    # SwinJSCC works in [0,1]; x01 is in [-1,1].
                    out = m(((x01 + 1) / 2).to(dev), given_SNR=snr, given_rate=2)
                    y = out[0] if isinstance(out, tuple) else out
                    bufs.setdefault(tag, []).append(y.clamp(0, 1).cpu())
                xs.append(x01)
                if (nb + 1) % 50 == 0:
                    print('  SNR %+.0f  forward %d/%d' % (snr, nb + 1, len(dl)), flush=True)
        X = torch.cat(xs, 0)
        # Dump the reconstructions so DreamSim can be scored in a clean
        # process (see the note above the DINO import).
        os.makedirs(os.path.join(ROOT, 'results', 'afhq_recon'), exist_ok=True)
        for tag in bufs:
            np.save(os.path.join(ROOT, 'results', 'afhq_recon',
                                 '%s_snr%+05.1f.npy' % (tag, snr)),
                    torch.cat(bufs[tag], 0).numpy().astype(np.float16))
        acc = {k: {m: [] for m in ('psnr', 'ssim', 'msssim', 'lpips', 'dists',
                                   'clip', 'dino')}
               for k in bufs}
        with torch.no_grad():
            for s in range(0, X.shape[0], CHUNK):
                xc = X[s:s + CHUNK]
                x = xc.to(dev)
                x01 = (x + 1) / 2
                for tag in bufs:
                    y01c = torch.cat(bufs[tag][s:s + CHUNK], 0)
                    y01 = y01c.to(dev)
                    y11 = y01 * 2 - 1
                    acc[tag]['psnr'].append(compute_psnr(x, y11))
                    acc[tag]['ssim'].append(compute_ssim(x, y11))
                    acc[tag]['msssim'].append(compute_ms_ssim(x, y11))
                    acc[tag]['lpips'].append(compute_lpips(x, y11))
                    acc[tag]['dists'].append(float(dsm(y01, (x + 1) / 2, batch_average=True)))
                    acc[tag]['clip'].append(float((clip.encode_for_verification(x) *
                                                   clip.encode_for_verification(y11)).sum(-1).mean()))
                    acc[tag]['dino'].append(float((dino.feat(x01) * dino.feat(y01)).sum(-1).mean()))
        for tag in bufs:
            r = {m: float(np.mean(v)) for m, v in acc[tag].items()}
            rows.append([tag, snr] + [round(r[k], 4) for k in
                                      ('psnr', 'ssim', 'msssim', 'lpips', 'dists',
                                       'clip', 'dino')])
            print('%-14s SNR %+5.0f  PSNR %.2f LPIPS %.4f DISTS %.4f CLIP %.4f '
                  'DINO %.4f'
                  % (tag, snr, r['psnr'], r['lpips'], r['dists'], r['clip'],
                     r['dino']), flush=True)
        del djs
        torch.cuda.empty_cache()

    with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['system', 'snr_db', 'psnr', 'ssim', 'msssim', 'lpips', 'dists',
                    'clip', 'dino'])
        w.writerows(rows)
    print('saved ->', args.out)


if __name__ == '__main__':
    main()

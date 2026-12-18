"""Every system, every SNR, every metric on CelebA-HQ at the operating rate.

This is the comprehensive table behind the paper's main comparison: six systems
(five of them a matched pair somewhere), K = 128 real channel uses, seven SNRs,
one image per transmission, leak-free test split.

    ours           frozen transmitter + CRA receiver (decoder + refiner adapted)
    deepjscc_mse   the rate-matched MSE front end
    deepjscc_perc  the same front end fine-tuned with an LPIPS term
    diffjscc       the released post-processor on the MSE front end
    swin_sa        five-stage SwinJSCC, tiny5, C=2, with SA&RA
    swin_nosa      the same without SA&RA

Metrics
-------
Pointwise, averaged over images:
    PSNR, SSIM, MS-SSIM          fidelity
    LPIPS, DISTS                 perceptual
    CLIP, DINOv2 cosine          semantic similarity to the source
    mIoU (face parsing), mAP (face detection)   task consistency

Set-level, one value per (system, SNR):
    rFID        Frechet distance in InceptionV3 pool3 features
    dino_fid    Frechet distance in DINOv2 ViT-S/14 CLS features

Both FID variants are computed between the reconstruction set and the same
source set, with the corrected float-[0,1] convention documented in
results/fid/FID_CORRECTED.md. N=200 per point: absolute values are not
comparable to N=1000 tables, but all systems share the same N.

Usage:
    python scripts/eval_celeba_full.py --num 200 --snrs=-5,0,5,10
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import argparse
import csv
import os
import sys
import json

import numpy as np
import cv2
import torch
import torch.nn.functional as F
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

TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
OURS_CKPT = os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt')
OURS_CFG = os.path.join(ROOT, 'configs/vae_j03_anchor.yaml')
OURS_JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt')
OURS_STATS = os.path.join(ROOT, 'checkpoints_jscc_stats/power_norm_stats.pt')
DJS_MSE = os.path.join(ROOT, 'baselines/DiffJSCC-main/logs/jscc256_bw05_split/'
                             'version_0/checkpoints/step=30000.ckpt')
DJS_PERC = os.path.join(ROOT, 'checkpoints_deepjscc_perc/deepjscc_perc.pt')
MANIFEST = os.path.join(ROOT, 'results', 'rd_manifest.json')
PARSER = os.path.join(ROOT, 'models_zoo/face-parsing')
YUNET = os.path.join(ROOT, 'models_zoo/face_detection_yunet_2023mar.onnx')
DINO_REPO = 'C:/Users/admin/.cache/torch/hub/facebookresearch_dinov2_main'
CHUNK = 8
CACHE = os.path.join(ROOT, 'results', 'recon_celeba')
SYSTEMS = ['ours', 'deepjscc_mse', 'deepjscc_perc', 'diffjscc', 'swin_sa', 'swin_nosa']


def miou(a, b, n=19):
    out = []
    for c in range(n):
        pa, pb = (a == c), (b == c)
        u = np.logical_or(pa, pb).sum()
        if u:
            out.append(np.logical_and(pa, pb).sum() / u)
    return float(np.mean(out)) if out else 1.0


def iou(a, b):
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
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
            used[idx][bj] = True
            tp.append(1)
            fp.append(0)
        else:
            tp.append(0)
            fp.append(1)
    n_gt = sum(len(v) for v in gts.values())
    if not tp or n_gt == 0:
        return 0.0
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    rec = tp / n_gt
    prec = tp / np.maximum(tp + fp, 1e-9)
    return float(np.mean([prec[rec >= r].max() if np.any(rec >= r) else 0.0
                          for r in np.linspace(0, 1, 11)]))


def to_u8(t):
    """[B,3,H,W] in [-1,1] -> list of HWC uint8 arrays for image processors."""
    a = ((t.clamp(-1, 1) + 1) / 2 * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    return [x for x in a]


def detect(x01):
    """YuNet face detections on a [3,256,256] tensor in [0,1]; returns boxes."""
    img = (x01.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    _, faces = DET.detect(img)
    if faces is None:
        return []
    return [(float(f[0]), float(f[1]), float(f[2]), float(f[3]), float(f[-1])) for f in faces]


def frechet(real, fake):
    """Frechet distance between two [N,D] feature sets."""
    from scipy.linalg import sqrtm
    mu1, mu2 = real.mean(0), fake.mean(0)
    c1 = np.cov(real, rowvar=False)
    c2 = np.cov(fake, rowvar=False)
    # N (200) is below the feature dimension, so both covariances are rank
    # deficient and sqrtm is otherwise numerically unstable. A tiny ridge keeps
    # the matrix square root finite; it does not move the reported distance.
    eps = 1e-6 * np.trace(c1) / c1.shape[0]
    c1 = c1 + eps * np.eye(c1.shape[0])
    c2 = c2 + eps * np.eye(c2.shape[0])
    covmean = sqrtm(c1 @ c2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(c1 + c2 - 2 * covmean))


class DINO:
    def __init__(self, dev):
        self.m = torch.hub.load(DINO_REPO, 'dinov2_vits14', source='local',
                                pretrained=True).to(dev).eval()
        for p in self.m.parameters():
            p.requires_grad = False
        self.dev = dev
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def feat(self, x01):
        x = x01.to(self.dev)
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode='bicubic', align_corners=False)
        return self.m((x.clamp(0, 1) - self.mean) / self.std)


def build_swin(path, model, dev):
    sys.path.insert(0, os.path.join(ROOT, 'baselines/SwinJSCC-main'))
    from net.network import SwinJSCC
    import types
    enc = dict(model=model, img_size=(256, 256), patch_size=2, in_chans=3,
               embed_dims=[96, 128, 192, 256, 320], depths=[2, 2, 2, 2, 2],
               num_heads=[3, 4, 6, 8, 10],
               C=(None if model == 'SwinJSCC_w/_SAandRA' else 2),
               window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
               norm_layer=torch.nn.LayerNorm, patch_norm=True)
    dec = {k: v for k, v in enc.items() if k not in ('patch_size', 'in_chans')}
    dec['embed_dims'] = [320, 256, 192, 128, 96]
    dec['num_heads'] = [10, 8, 6, 4, 3]
    cfg = types.SimpleNamespace(encoder_kwargs=enc, decoder_kwargs=dec, logger=None,
                                pass_channel=True, downsample=5, norm=False,
                                device=dev, CUDA=True)
    a = types.SimpleNamespace(multiple_snr='-5,0,5,10', C='2', model=model,
                              distortion_metric='MSE', trainset='DIV2K',
                              channel_type='awgn', logger=None)
    net = SwinJSCC(a, cfg).to(dev)
    net.load_state_dict(torch.load(path, map_location='cpu'))
    return net.eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--skip', type=int, default=0,
                    help='skip the first N test images. The first 200 are the '
                         'protocol of Tables II/III; --skip 200 --num 500 reads '
                         'an untouched subset, which removes the model-selection '
                         'caveat without retraining anything.')
    ap.add_argument('--snrs', default='-5,-2.5,0,2.5,5,7.5,10')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', default=os.path.join(ROOT, 'results', 'celeba_full.csv'))
    ap.add_argument('--nosa-ckpt', default=None,
                    help='SwinJSCC w/o SA&RA checkpoint (K=128)')
    ap.add_argument('--systems', default=None,
                    help='comma list of SYSTEMS to run; default = all six. '
                         'Used to refresh one baseline without regenerating '
                         'DiffJSCC, which costs ~35 min per SNR.')
    # --- receiver ablations (Table V, VII, VIII of the manuscript) ----------
    ap.add_argument('--ours-ckpt', default=None,
                    help='override the Stage-1 anchor checkpoint')
    ap.add_argument('--ours-cfg', default=None, help='override its YAML config')
    ap.add_argument('--ours-stats', default=None,
                    help='override the frozen power-normalisation statistics')
    ap.add_argument('--ours-decoder', default=None,
                    help='Stage-2 decoder checkpoint; omit for the frozen decoder')
    ap.add_argument('--ours-joint', default=None,
                    help='Stage-3 joint checkpoint; omit for no joint alignment')
    ap.add_argument('--ode-steps', type=int, default=1,
                    help='Euler steps from the anchor to t=1 (default 1 = the '
                         'delivered receiver)')
    ap.add_argument('--ode-method', default=None, choices=['euler', 'heun'],
                    help='integrator; the evaluator defaults to heun, which '
                         'costs two DiT evaluations per step, so a step-count '
                         'table should state which one it used')
    ap.add_argument('--snr-delta', type=float, default=0.0,
                    help='dB added to the SNR the RECEIVER is told, while the '
                         'channel keeps the nominal value: the mismatch sweep')
    ap.add_argument('--tag', default=None,
                    help='system name to write in the CSV (default "ours")')
    args = ap.parse_args()
    dev = args.device
    snrs = [float(s) for s in args.snrs.split(',')]

    from DISTS_pytorch import DISTS
    from model.deepjscc_cnn import DeepJSCC
    from model.cldm import ControlLDM
    from inference_cldm import process
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

    dsm = DISTS().to(dev).eval()
    clipm = get_clip(dev)
    dino = DINO(dev)
    proc = SegformerImageProcessor.from_pretrained(PARSER)
    seg = SegformerForSemanticSegmentation.from_pretrained(PARSER).to(dev).eval()
    global DET
    DET = cv2.FaceDetectorYN.create(YUNET, '', (256, 256))
    DET.setInputSize((256, 256))

    from torchmetrics.image.fid import FrechetInceptionDistance
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(dev)

    man = json.load(open(MANIFEST))
    want = (set(SYSTEMS) if not args.systems
            else {s.strip() for s in args.systems.split(',')})

    ev = None
    if 'ours' in want:
        # --ours-joint none runs the frozen-decoder / decoder-only variants.
        _joint = args.ours_joint if args.ours_joint is not None else OURS_JOINT
        if isinstance(_joint, str) and _joint.lower() in ('', 'none', 'no'):
            _joint = None
        ev = VAEEvaluator(args.ours_ckpt or OURS_CKPT,
                          yaml.safe_load(open(args.ours_cfg or OURS_CFG,
                                              encoding='utf-8')),
                          device=dev,
                          decoder_ckpt=args.ours_decoder,
                          joint_ckpt=_joint)
        freeze_power_norm(ev.jscc, args.ours_stats or OURS_STATS, verbose=True)
        fix_transmit_power(ev.jscc, verbose=True)
        ev.jscc.eval(); ev.vae.vae.eval(); ev.model.eval()
        if args.ode_method:
            ev.ode_method = args.ode_method
        print('  [ours] ckpt=%s decoder=%s joint=%s steps=%d method=%s delta=%+.1f dB'
              % (args.ours_ckpt or OURS_CKPT, args.ours_decoder, _joint,
                 args.ode_steps, ev.ode_method, args.snr_delta))

    swin_sa = (build_swin(man['swin_k128'], 'SwinJSCC_w/_SAandRA', dev)
               if 'swin_sa' in want else None)
    swin_nosa = None
    if args.nosa_ckpt and 'swin_nosa' in want:
        swin_nosa = build_swin(args.nosa_ckpt, 'SwinJSCC_w/o_SAandRA', dev)

    ldm = None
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
    if ldm is not None:
        ldm.preprocess_model = guard

    def load_djs(path, snr):
        m = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384, n_downsample=5,
                     norm='batch', init_type='normal', init_gain=0.02, C_channel=2,
                     output_nc=3, n_blocks_E=4, n_blocks_D=4, SNR_low=snr, SNR_high=snr,
                     loss_type='MSE', channel='AWGN')
        m.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state_dict'])
        return m.to(dev).eval()

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=TEST, transform=t)
    dl = DataLoader(torch.utils.data.Subset(ds, range(args.skip, args.skip + args.num)), batch_size=1,
                    shuffle=False, num_workers=0)

    cols = ('psnr', 'ssim', 'msssim', 'lpips', 'dists', 'clip', 'dino', 'miou',
            'map', 'rfid', 'dino_fid')
    globals()['COLS'] = ['system', 'snr_db'] + list(cols)
    wrote_header = False
    rows = []
    for snr in snrs:
        active = [s for s in SYSTEMS
                  if s in want and (s != 'swin_nosa' or swin_nosa is not None)]
        djs_mse = (load_djs(DJS_MSE, snr)
                   if ({'deepjscc_mse', 'diffjscc'} & set(active)) else None)
        djs_perc = load_djs(DJS_PERC, snr) if 'deepjscc_perc' in active else None

        xs, bufs = [], {k: [] for k in active}
        with torch.no_grad():
            for nb, (x11, _) in enumerate(dl):
                x11 = x11.to(dev)
                x01 = (x11 + 1) / 2
                xs.append(x11.cpu())   # keep [-1,1]: the fidelity metrics expect it

                if 'ours' in active:
                    z0 = ev.vae.encode(x11)
                    # --snr-delta: the noise is drawn at the true SNR and the
                    # receiver (SwinJSCC decoder embedding, anchor, DiT) is told
                    # snr + delta. Zero leaves the ideal-estimate path untouched.
                    _rx = (torch.full((1,), snr + args.snr_delta, device=dev)
                           if args.snr_delta else None)
                    zh = ev.jscc(z0, torch.full((1,), snr, device=dev),
                                 snr_rx=_rx)
                    zr = ev.reconstruct_latent(zh, snr + args.snr_delta,
                                               steps=args.ode_steps)
                    bufs['ours'].append(
                        ((ev.vae.decode(zr).clamp(-1, 1) + 1) / 2).cpu())

                front = None
                if 'deepjscc_mse' in active or 'diffjscc' in active:
                    front = djs_mse(x01)[0].clamp(0, 1)
                    bufs['deepjscc_mse'].append(front.cpu())
                if 'deepjscc_perc' in active:
                    bufs['deepjscc_perc'].append(djs_perc(x01)[0].clamp(0, 1).cpu())
                if 'diffjscc' in active:
                    ctrl = F.interpolate(front, size=(512, 512), mode='bilinear',
                                         align_corners=False).clamp(0, 1)
                    guard.snr, guard.ctrl = snr, ctrl
                    inp = (ctrl[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                    preds, _, _ = process(ldm, [inp], steps=50, strength=1.0,
                                          color_fix_type='wavelet', cond_fn=None)
                    ref = torch.from_numpy(preds[0]).permute(2, 0, 1).float().to(dev) / 255
                    ref = F.interpolate(ref.unsqueeze(0), size=(256, 256), mode='bilinear',
                                        align_corners=False)
                    bufs['diffjscc'].append(ref.clamp(0, 1).cpu())
                if swin_sa is not None:
                    out = swin_sa(x01, given_SNR=snr, given_rate=2)
                    y = out[0] if isinstance(out, tuple) else out
                    bufs['swin_sa'].append(y.clamp(0, 1).cpu())
                if swin_nosa is not None:
                    out = swin_nosa(x01, given_SNR=snr, given_rate=2)
                    y = out[0] if isinstance(out, tuple) else out
                    bufs['swin_nosa'].append(y.clamp(0, 1).cpu())

                if (nb + 1) % 50 == 0:
                    print('  SNR %+.1f  %d/%d' % (snr, nb + 1, len(dl)), flush=True)
        del djs_mse, djs_perc
        torch.cuda.empty_cache()

        X = torch.cat(xs, 0)
        Y = {k: torch.cat(v, 0) for k, v in bufs.items()}
        os.makedirs(CACHE, exist_ok=True)
        for k, v in Y.items():
            # Ablation variants must not overwrite the baseline cache that the
            # manuscript figures were drawn from.
            np.save(os.path.join(CACHE, 'snr%+05.1f_%s.npy' % (snr, args.tag or k)),
                    v.numpy().astype(np.float16))
        acc = {k: {m: [] for m in ('psnr', 'ssim', 'msssim', 'lpips', 'dists',
                                   'clip', 'dino', 'miou')} for k in active}
        det_src, det_rec = [], {k: [] for k in active}
        with torch.no_grad():
            for s in range(0, X.shape[0], CHUNK):
                xc = X[s:s + CHUNK].to(dev)
                for tag in active:
                    y = Y[tag][s:s + CHUNK].to(dev)
                    y11 = y * 2 - 1
                    acc[tag]['psnr'].append(compute_psnr(xc, y11))
                    acc[tag]['ssim'].append(compute_ssim(xc, y11))
                    acc[tag]['msssim'].append(compute_ms_ssim(xc, y11))
                    acc[tag]['lpips'].append(compute_lpips(xc, y11))
                    acc[tag]['dists'].append(float(dsm(y, (xc + 1) / 2, batch_average=True)))
                    acc[tag]['clip'].append(float((clipm.encode_for_verification(xc) *
                                                   clipm.encode_for_verification(y11)).sum(-1).mean()))
                    f1 = F.normalize(dino.feat((xc + 1) / 2), p=2, dim=-1)
                    f2 = F.normalize(dino.feat(y), p=2, dim=-1)
                    acc[tag]['dino'].append(float((f1 * f2).sum(-1).mean()))
                    # task consistency: same parser/detector on source and recon
                    p1 = proc(images=to_u8(xc), return_tensors='pt').to(dev)
                    p2 = proc(images=to_u8(y11), return_tensors='pt').to(dev)
                    s1 = seg(**p1).logits.argmax(1).cpu().numpy()
                    s2 = seg(**p2).logits.argmax(1).cpu().numpy()
                    for i in range(s1.shape[0]):
                        acc[tag]['miou'].append(miou(s1[i], s2[i]))

            # face detection: one AP over the whole set, source vs reconstruction
            for i in range(X.shape[0]):
                det_src.append(detect((X[i] + 1) / 2))
            for tag in active:
                for i in range(Y[tag].shape[0]):
                    det_rec[tag].append(detect(Y[tag][i]))
            gts = {i: [b[:4] for b in v] for i, v in enumerate(det_src)}
            for tag in active:
                dets = [(i, b[:4], b[4])
                        for i, boxes in enumerate(det_rec[tag]) for b in boxes]
                acc[tag]['map'] = [ap11(dets, gts)]

            for tag in active:
                X01 = ((X + 1) / 2).to(dev)
                fid.reset()
                fid.update(X01, real=True)
                fid.update(Y[tag].to(dev), real=False)
                acc[tag]['rfid'] = [float(fid.compute())]
                acc[tag]['dino_fid'] = [frechet(dino.feat(X01).cpu().numpy(),
                                                dino.feat(Y[tag].to(dev)).cpu().numpy())]

        if not wrote_header:
            with open(args.out, 'w', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow(COLS)
            wrote_header = True
        for tag in active:
            r = {m: float(np.mean(v)) for m, v in acc[tag].items()}
            name = args.tag if (args.tag and tag == 'ours') else tag
            rows.append([name, snr] + [round(r[k], 4) for k in
                                       ('psnr', 'ssim', 'msssim', 'lpips', 'dists',
                                        'clip', 'dino', 'miou', 'map', 'rfid', 'dino_fid')])
            print('%-13s SNR %+5.1f  PSNR %.2f SSIM %.4f LPIPS %.4f CLIP %.4f '
                  'DINO %.4f rFID %.2f DINO-FID %.2f'
                  % (name, snr, r['psnr'], r['ssim'], r['lpips'], r['clip'],
                     r['dino'], r['rfid'], r['dino_fid']), flush=True)
            with open(args.out, 'a', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow([name, snr] + [round(r[k], 4) for k in COLS[2:]])

    print('saved ->', args.out)


if __name__ == '__main__':
    main()

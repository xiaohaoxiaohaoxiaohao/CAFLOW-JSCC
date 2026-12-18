"""CelebA-HQ qualitative panel at 10 dB with the retrained CDDM added.

Same source images, same checkpoints and same per-cell PSNR/LPIPS convention
as ``make_qualitative_celeba_batch.py``; the CDDM cell is read from the PNGs
that ``eval_JSCC_with_CDDM`` dumped, so it is exactly the forward pass that
produced the table row.

    Source | Ours CRA | DeepJSCC | DiffJSCC | SwinJSCC | CDDM

Usage:
    python scripts/make_qualitative_celeba_cddm.py --image-idxs 8
    python scripts/make_qualitative_celeba_cddm.py --image-idxs 0,3,8 \
        --tag qual_celeba_cddm3
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys, os, argparse, types, csv
import numpy as np
import torch
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from torchvision import datasets, transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = ROOT
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'baselines/DiffJSCC-main'))
from eval_vae import VAEEvaluator, compute_psnr, compute_lpips          # noqa
from power_norm_fix import freeze_power_norm, fix_transmit_power        # noqa

TEST = os.path.join(DATA, 'splits/celeba_hq_256/test')
CKPT = os.path.join(ROOT, 'checkpoints_j03_anchor_det/model_vae_050000.pt')
CFG = os.path.join(ROOT, 'configs/vae_j03_anchor.yaml')
JOINT = os.path.join(ROOT, 'checkpoints_vae_joint_ft_det/joint_ft_det.pt')
STATS = os.path.join(ROOT, 'checkpoints_jscc_stats/power_norm_stats.pt')
DJS = os.path.join(ROOT, 'baselines/DiffJSCC-main/logs/jscc256_bw05_split/'
                         'version_0/checkpoints/step=30000.ckpt')
SWIN = os.path.join(ROOT, 'baselines/SwinJSCC-main/history/2026-11-30_22-46-34/'
                          'models/2026-11-30_22-46-34_EP80.model')
CDDM_REC = os.path.join(ROOT, 'baselines/cddm/run_1_3072/recon')
OUTDIR = os.path.join(ROOT, 'paper', 'qual_celeba_cddm')

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral'],
    'mathtext.fontset': 'stix', 'font.size': 8,
})

COLS = ['Source', 'Ours CRA\n(128 sym)', 'DeepJSCC\n(128 sym)',
        'DiffJSCC\n(128 sym)', 'SwinJSCC\n(128 sym)', 'CDDM\n(128 sym)']
SYSTEMS = ['ours', 'deepjscc', 'diffjscc', 'swin', 'cddm']
TITLES = dict(zip(SYSTEMS, COLS[1:]))


def parse_idxs(s):
    out = []
    for part in s.split(','):
        if '-' in part:
            a, b = part.split('-')
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def build_swin4(ckpt, dev):
    sys.path.insert(0, os.path.join(ROOT, 'baselines/SwinJSCC-main'))
    from net.network import SwinJSCC
    enc = dict(model='SwinJSCC_w/_SAandRA', img_size=(256, 256), patch_size=2,
               in_chans=3, embed_dims=[96, 128, 192, 256, 320],
               depths=[2, 2, 2, 2, 2], num_heads=[3, 4, 6, 8, 10], C=None,
               window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
               norm_layer=torch.nn.LayerNorm, patch_norm=True)
    dec = {k: v for k, v in enc.items() if k not in ('patch_size', 'in_chans')}
    dec['embed_dims'] = [320, 256, 192, 128, 96]
    dec['num_heads'] = [10, 8, 6, 4, 3]
    cfg = types.SimpleNamespace(encoder_kwargs=enc, decoder_kwargs=dec,
                                logger=None, pass_channel=True, downsample=5,
                                norm=False, device=dev, CUDA=True)
    a = types.SimpleNamespace(multiple_snr='-5,0,5,10', C='2',
                              model='SwinJSCC_w/_SAandRA',
                              distortion_metric='MSE', trainset='DIV2K',
                              channel_type='awgn', logger=None)
    net = SwinJSCC(a, cfg).to(dev)
    net.load_state_dict(torch.load(ckpt, map_location='cpu'))
    return net.eval()


def build_deepjscc(snr, dev):
    from model.deepjscc_cnn import DeepJSCC
    m = DeepJSCC(input_nc=3, ngf=64, max_ngf_E=384, max_ngf_D=384,
                 n_downsample=5, norm='batch', init_type='normal',
                 init_gain=0.02, C_channel=2, output_nc=3, n_blocks_E=4,
                 n_blocks_D=4, SNR_low=snr, SNR_high=snr, loss_type='MSE',
                 channel='AWGN')
    m.load_state_dict(torch.load(DJS, map_location='cpu',
                                 weights_only=False)['state_dict'])
    return m.to(dev).eval()


def load_cddm(idx):
    """CDDM cell from the dump, as float [0,1] on the same 200-image order."""
    p = os.path.join(CDDM_REC, '%05d.png' % idx)
    a = np.asarray(Image.open(p).convert('RGB'), dtype=np.float32) / 255.0
    return torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image-idxs', default='8')
    ap.add_argument('--snrs', default='10')
    ap.add_argument('--steps', type=int, default=50)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--outdir', default=OUTDIR)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--drop', default='',
                    help='comma list of systems to omit, e.g. swin')
    ap.add_argument('--titlefs', type=float, default=8.0)
    ap.add_argument('--annfs', type=float, default=6.8)
    ap.add_argument('--colw', type=float, default=1.46,
                    help='inches per column; 1.22 gives six columns at '
                         'the width of the five-column panel')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    dev = args.device
    snrs = [float(s) for s in args.snrs.split(',')]
    idxs = parse_idxs(args.image_idxs)
    drop = {s.strip() for s in args.drop.split(',') if s.strip()}
    systems = [s for s in SYSTEMS if s not in drop]
    cols = ['Source'] + [TITLES[s] for s in systems]
    os.makedirs(args.outdir, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from model.cldm import ControlLDM
    from inference_cldm import process

    t = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256),
                            transforms.ToTensor(),
                            transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(root=TEST, transform=t)

    print('[load] VAE evaluator', flush=True)
    ev = VAEEvaluator(CKPT, yaml.safe_load(open(CFG, encoding='utf-8')),
                      device=dev, joint_ckpt=JOINT)
    freeze_power_norm(ev.jscc, STATS, verbose=False)
    fix_transmit_power(ev.jscc, verbose=False)
    ev.jscc.eval(); ev.vae.vae.eval(); ev.model.eval()

    class Guard(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ctrl, self.snr = None, 10.0

        def forward(self, z):
            return (self.ctrl.to(z.device, z.dtype),
                    torch.full((z.shape[0], 1), self.snr, device=z.device), None)

    print('[load] DiffJSCC post-processor', flush=True)
    guard = Guard()
    ldm = ControlLDM.from_pretrained(os.path.join(ROOT, 'baselines/DiffJSCC-main/checkpoint'))
    ldm.eval().to(dev)
    ldm.preprocess_model = guard

    print('[load] DeepJSCC / SwinJSCC', flush=True)
    djs = {s: build_deepjscc(s, dev) for s in snrs}
    swin = build_swin4(SWIN, dev)

    rows = []
    grid = np.zeros((len(idxs), len(cols), 256, 256, 3), dtype=np.float32)
    note = {}
    for r, idx in enumerate(idxs):
        x = ds[idx][0].unsqueeze(0).to(dev)
        grid[r, 0] = ((x[0].cpu() + 1) / 2).permute(1, 2, 0).numpy()
        for c, snr in enumerate(snrs):
            with torch.no_grad():
                z0 = ev.vae.encode(x)
                zh = ev.jscc(z0, torch.full((1,), snr, device=dev))
                zr = ev.reconstruct_latent(zh, snr, steps=1)
                ours = (ev.vae.decode(zr).clamp(-1, 1) + 1) / 2

                front = djs[snr]((x + 1) / 2)[0].clamp(0, 1)

                ctrl = TF.resize(front, [512, 512], antialias=True)
                guard.snr, guard.ctrl = snr, ctrl
                inp = (ctrl[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
                preds, _, _ = process(ldm, [inp], steps=args.steps, strength=1.0,
                                      color_fix_type='wavelet', cond_fn=None)
                ref = torch.from_numpy(preds[0]).permute(2, 0, 1).float().to(dev) / 255
                ref256 = TF.resize(ref.unsqueeze(0), [256, 256], antialias=True)

                sw = swin(((x + 1) / 2), given_SNR=snr, given_rate=2)
                sw = (sw[0] if isinstance(sw, tuple) else sw).clamp(0, 1)

                cddm = load_cddm(idx).to(dev)
            outs = dict(ours=ours, deepjscc=front, diffjscc=ref256,
                        swin=sw, cddm=cddm)

            for j, s in enumerate(systems, start=1):
                y = outs[s]
                grid[r, j] = y[0].permute(1, 2, 0).cpu().numpy()
                p, l = compute_psnr(x, y * 2 - 1), compute_lpips(x, y * 2 - 1)
                note[(r, j)] = (p, l)
                rows.append(dict(idx=idx, snr=snr, system=s,
                                 psnr=round(float(p), 3),
                                 lpips=round(float(l), 4)))
            print('  idx %02d  SNR %+5.0f  ' % (idx, snr)
                  + '  '.join('%s %.2f/%.3f' % (s, *note[(r, j)])
                              for j, s in enumerate(systems, start=1)),
                  flush=True)

    fig, axes = plt.subplots(len(idxs), len(cols),
                             figsize=(args.colw * len(cols), args.colw * 1.096 * len(idxs)),
                             squeeze=False)
    for r in range(len(idxs)):
        for c in range(len(cols)):
            ax = axes[r][c]
            ax.imshow(np.clip(grid[r, c], 0, 1))
            ax.set_xticks([]); ax.set_yticks([])
            if (r, c) in note:
                p, l = note[(r, c)]
                ax.text(0.04, 0.045, '%.1f / %.3f' % (p, l),
                        transform=ax.transAxes, fontsize=args.annfs, color='white',
                        bbox=dict(boxstyle='round,pad=0.18', fc='black',
                                  alpha=0.6, lw=0))
            if r == 0:
                ax.set_title(cols[c], fontsize=args.titlefs)
        axes[r][0].set_ylabel('%g dB' % snrs[r], fontsize=8.5)
    fig.tight_layout(pad=0.1, h_pad=0.25, w_pad=0.12)
    tag = args.tag or ('qual_celeba_cddm' if len(idxs) == 1
                       else 'qual_celeba_cddm_%s' % '_'.join(map(str, idxs)))
    for d in (args.outdir, os.path.join(ROOT, 'paper', 'figures', 'celeba')):
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, '%s.png' % tag), dpi=300,
                    bbox_inches='tight')
    plt.close(fig)

    with open(os.path.join(args.outdir, '%s.csv' % tag), 'w', newline='',
              encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=['idx', 'snr', 'system', 'psnr', 'lpips'])
        w.writeheader()
        w.writerows(rows)
    print('saved %s.png (+ csv) -> %s' % (tag, args.outdir))


if __name__ == '__main__':
    main()

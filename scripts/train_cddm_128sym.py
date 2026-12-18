"""Train CDDM end-to-end at 1/3072 CBR on the leak-free CelebA-HQ split.

Reproduces the four-stage pipeline of Wu et al. (TWC 2024) with the authors'
own modules and training functions:

    stage jscc   : JSCC encoder + decoder, AWGN
    stage cddm   : channel-denoising diffusion UNet on the frozen encoder latent
    stage redec  : re-fit the decoder through the diffusion sampler
    stage eval   : evaluate the full receiver

The only change to their recipe is the rate knob: 5 Swin stages and C real
latent channels give
an 8x8 latent with 2 real channels = 64 complex symbols = 128 real symbols,
i.e. CBR = feature.numel()/2/input.numel() = 1/3072 -- the operating point of
the paper.  Nothing is truncated.

Usage:
    python train_cddm_128sym.py --stage probe
    python train_cddm_128sym.py --stage jscc   [--epochs 80]
    python train_cddm_128sym.py --stage cddm   [--epochs 200]
    python train_cddm_128sym.py --stage redec  [--epochs 3]
    python train_cddm_128sym.py --stage eval   [--num 200]
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import torch

CDDM = os.path.join(ROOT, 'baselines/cddm/CDDM')
if not os.environ.get('HF_HOME'):
    os.environ['HF_HOME'] = os.environ.setdefault('HF_HOME', os.path.join(DATA, 'hf_cache'))
sys.path.insert(0, CDDM)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))

import Diffusion.Diffusion as DD                       # noqa: E402
from Autoencoder.net.encoder import JSCC_Encoder       # noqa: E402
from Autoencoder.net.decoder import JSCC_Decoder       # noqa: E402
from Diffusion.Model import UNet                       # noqa: E402

# their train.py parses argv at import and pins CUDA_VISIBLE_DEVICES=1,
# so import it with a neutral argv and restore the device visibility after.
_argv = sys.argv
sys.argv = [sys.argv[0]]
import train as CDDM_TRAIN                             # noqa: E402
from Diffusion.Train import (train_JSCC_with_CDDM,     # noqa: E402
                             train_CHDDIM,
                             eval_JSCC_with_CDDM)
sys.argv = _argv
os.environ.pop('CUDA_VISIBLE_DEVICES', None)

DD.print = lambda *a, **k: None   # their trainer prints t every step

SPLIT = os.path.join(DATA, 'splits/celeba_hq_256')
OUT = os.path.join(ROOT, 'baselines/cddm/run_1_3072')

EMBED = [128, 192, 256, 320, 320]
DEPTHS = [2, 2, 6, 2, 2]
HEADS = [4, 6, 8, 10, 10]
C = 2
SNR = 10.0
# Fixed UNet width. The upstream recipe scales it with C (16*C), which would
# hand the high-rate CDDM models a wider network as well as a wider interface
# and confound the rate comparison; 16*C equals this value at C=2, so the
# CelebA 1/3072 run is reproduced exactly.
UNET_CH = 32


def paths():
    return SimpleNamespace(
        encoder=os.path.join(OUT, 'encoder.pt'),
        decoder=os.path.join(OUT, 'decoder.pt'),
        cddm=os.path.join(OUT, 'cddm.pt'),
        re_decoder=os.path.join(OUT, 'decoder_re.pt'),
        log=os.path.join(OUT, 'train_log.txt'),
    )


def build():
    p = paths()
    os.makedirs(OUT, exist_ok=True)
    enc_kw = dict(img_size=(256, 256), patch_size=2, in_chans=3,
                  embed_dims=EMBED, depths=DEPTHS, num_heads=HEADS, C=C,
                  window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                  norm_layer=torch.nn.LayerNorm, patch_norm=True)
    dec_kw = dict(img_size=(256, 256), embed_dims=EMBED[::-1],
                  depths=DEPTHS[::-1], num_heads=HEADS[::-1], C=C,
                  window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                  norm_layer=torch.nn.LayerNorm, patch_norm=True)

    config = SimpleNamespace(
        dataset='CelebA',
        image_dims=(3, 256, 256),
        train_data_dir=os.path.join(SPLIT, 'train'),
        test_data_dir=os.path.join(SPLIT, 'test'),
        channel_type='awgn',
        device=torch.device('cuda:0'), CUDA=True, device_ids=[0],
        C=C,
        batch_size=8, test_batch=1, CDDM_batch=32,
        encoder_kwargs=enc_kw, decoder_kwargs=dec_kw,
        encoder_path=p.encoder, decoder_path=p.decoder,
        re_decoder_path=p.re_decoder,
        SNRs=SNR,
        epoch=80, save_model_freq=2,
        retrain_epoch=3, retrain_save_model_freq=1,
        learning_rate=1e-4, loss_function='MSE',
        bandwidth_cut=None,
        encoder_path_out=p.encoder,
    )

    CHDDIM_config = SimpleNamespace(
        C=C, large_snr=0,
        T=1000, noise_schedule=1,
        snr_max=1e-4, snr_min=0.02,        # beta_1, beta_T
        t_max=10.0,
        channel=UNET_CH, channel_mult=[1, 2, 2], attn=[1],
        num_res_blocks=2, dropout=0.1, grad_clip=1.0,
        lr=1e-4, multiplier=2., epoch=200,
        save_model_freq=10, re_weight=True,
        save_path=p.cddm,
        device_ids=[0],
    )
    return config, CHDDIM_config


def encoder_only():
    e = JSCC_Encoder(**build()[0].encoder_kwargs).cuda()
    return e


def probe():
    p = paths()
    os.makedirs(OUT, exist_ok=True)
    cfg, _ = build()
    enc = JSCC_Encoder(**cfg.encoder_kwargs).cuda().eval()
    dec = JSCC_Decoder(**cfg.decoder_kwargs).cuda().eval()
    x = torch.rand(8, 3, 256, 256, device='cuda')
    f = enc(x)
    print('latent', tuple(f.shape), 'CBR %.6f' % (f.numel() / 2 / x.numel()),
          '=> %.1f complex symbols' % (f.numel() / 2 / x.shape[0]))
    print('recon', tuple(dec(f).shape))
    print('enc params %.2fM  dec params %.2fM'
          % (sum(q.numel() for q in enc.parameters()) / 1e6,
             sum(q.numel() for q in dec.parameters()) / 1e6))

    chddim = UNet(T=1000, ch=32, ch_mult=[1, 2, 2], attn=[1],
                  num_res_blocks=2, dropout=0.1, input_channel=C).cuda().eval()
    print('cddm params %.2fM' % (sum(q.numel() for q in chddim.parameters()) / 1e6))

    samp = DD.ChannelDiffusionSampler(chddim, 1, 10.0, 1e-4, 0.02, 1000).cuda()
    t_start = int(samp.match_snr_t(torch.tensor(SNR)).item()) + 1
    print('reverse steps at %.0f dB: %d   (snr[t]=%.2f dB)'
          % (SNR, t_start, float(samp.snr[t_start - 1])))

    # forward-only sampler throughput at the operating point
    n = 16
    fr = torch.randn(n, C, 8, 8, device='cuda')
    f = fr[:, :, :4, :] + 1j * fr[:, :, 4:, :]          # (B, C, H/2, W) complex
    h = torch.ones_like(f)
    t0 = time.time()
    with torch.no_grad():
        _ = samp(f, SNR, SNR, h, 'awgn')
    torch.cuda.synchronize()
    dt = time.time() - t0
    print('sampler %.2f s / %d imgs = %.0f img/s' % (dt, n, n / dt))

    # one training step of each stage
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), 1e-4)
    for _ in range(2):
        opt.zero_grad()
        dec(enc(x)).mean().backward()
        opt.step()
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(3):
        opt.zero_grad()
        dec(enc(x)).mean().backward()
        opt.step()
    torch.cuda.synchronize()
    dt = (time.time() - t0) / 3
    print('jscc %.2f s/step  %.0f img/s  -> %.1f min/epoch(27k)  mem %.1f GB'
          % (dt, 8 / dt, 27000 / (8 / dt) / 60,
             torch.cuda.max_memory_allocated() / 1e9))


def main():
    global C, SPLIT, OUT, SNR
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', default='probe',
                    choices=['probe', 'jscc', 'cddm', 'redec', 'eval', 'all'])
    ap.add_argument('--epochs', type=int, default=0)
    ap.add_argument('--num', type=int, default=200)
    ap.add_argument('--C', type=int, default=2,
                    help='real latent channels; CBR = C/3072, so C=2/4/8/16 '
                         'are K=128/256/512/1024 real symbols at 256x256')
    ap.add_argument('--split', default=SPLIT,
                    help='split root holding train/ and test/ ImageFolders')
    ap.add_argument('--out-dir', default=OUT,
                    help='where encoder.pt / cddm.pt / decoder_re.pt live')
    ap.add_argument('--lr', type=float, default=1e-4,
                    help='learning rate for the jscc and redec stages; the '
                         'upstream 1e-4 diverges on AFHQ after ~20 epochs')
    ap.add_argument('--clip', type=float, default=0.0,
                    help='gradient-norm clip for the jscc stage (0 = upstream '
                         'behaviour, no clipping)')
    ap.add_argument('--smoke', action='store_true',
                    help='run every stage on a 64-image subset')
    ap.add_argument('--resume', action='store_true',
                    help='warm-start the jscc stage from encoder.pt/decoder.pt '
                         'already in --out-dir instead of training from '
                         'scratch (the upstream loop has no resume path)')
    ap.add_argument('--start-epoch', type=int, default=None,
                    help='epoch the warm start continues from; default is the '
                         'encoder.pt.epoch marker written next to the weights, '
                         'else 0')
    ap.add_argument('--snr', type=float, default=10.0,
                    help='SNR (dB) of the eval stage; the receiver is '
                         'conditioned on the same value (perfect CSI)')
    ap.add_argument('--eval-out', default='',
                    help='directory for the eval-stage reconstructions; '
                         'default is --out-dir/recon')
    args = ap.parse_args()

    C, SPLIT, OUT = args.C, args.split, args.out_dir
    SNR = args.snr

    cfg, chcfg = build()
    cfg.learning_rate = args.lr
    cfg.grad_clip = args.clip
    chcfg.lr = args.lr
    if args.resume:
        _p = paths()
        if not (os.path.exists(_p.encoder) and os.path.exists(_p.decoder)):
            sys.exit('--resume: %s / %s not found' % (_p.encoder, _p.decoder))
        _se = args.start_epoch
        if _se is None:
            _mk = _p.encoder + '.epoch'
            _se = int(open(_mk).read().strip()) if os.path.exists(_mk) else 0
        cfg.init_encoder = _p.encoder
        cfg.init_decoder = _p.decoder
        cfg.start_epoch = _se
        print('[resume] jscc warm start at epoch %d' % _se, flush=True)
    if args.smoke:
        import torch.utils.data as tud
        import Autoencoder.data.datasets as D
        import Diffusion.Train as DT
        TR = CDDM_TRAIN
        orig = D.get_loader

        def small(c):
            tr, te = orig(c)
            tr = tud.DataLoader(tud.Subset(tr.dataset, list(range(64))),
                                batch_size=c.batch_size, shuffle=True,
                                drop_last=True, num_workers=0)
            te = tud.DataLoader(tud.Subset(te.dataset, list(range(16))),
                                batch_size=c.test_batch, shuffle=False,
                                num_workers=0)
            return tr, te
        TR.get_loader = small
        DT.get_loader = small
        sd = os.path.join(OUT, 'smoke')
        os.makedirs(sd, exist_ok=True)
        cfg.encoder_path = os.path.join(sd, 'encoder.pt')
        cfg.decoder_path = os.path.join(sd, 'decoder.pt')
        cfg.re_decoder_path = os.path.join(sd, 'decoder_re.pt')
        chcfg.save_path = os.path.join(sd, 'cddm.pt')
        cfg.save_model_freq = 1
        chcfg.save_model_freq = 1
        cfg.retrain_save_model_freq = 1
        if not args.epochs:
            args.epochs = 2
    if args.epochs:
        cfg.epoch = args.epochs
        cfg.retrain_epoch = args.epochs
        chcfg.epoch = args.epochs

    if args.stage == 'probe':
        probe()
        return

    if args.stage == 'all':
        for s in ('jscc', 'cddm', 'redec', 'eval'):
            run_stage(s, cfg, chcfg, args,
                      keep_epochs=args.epochs if args.smoke else 0)
            print('[chain] finished %s at %s' % (s, time.strftime('%H:%M:%S')),
                  flush=True)
        return
    run_stage(args.stage, cfg, chcfg, args, keep_epochs=args.epochs)


def run_stage(stage, cfg, chcfg, args, keep_epochs=0):
    t0 = time.time()
    if stage == 'jscc':
        cfg.epoch = keep_epochs or 80
        CDDM_TRAIN.train_JSCC_seqeratly(cfg)
    elif stage == 'cddm':
        chcfg.epoch = keep_epochs or 200
        train_chddim_cached(cfg, chcfg)
    elif stage == 'redec':
        cfg.retrain_epoch = keep_epochs or 3
        train_JSCC_with_CDDM(cfg, chcfg)
    elif stage == 'eval':
        import torch.utils.data as tud
        import Diffusion.Train as DT
        orig = DT.get_loader

        def limited(c):
            tr, te = orig(c)
            n = min(args.num, len(te.dataset))
            te = tud.DataLoader(tud.Subset(te.dataset, list(range(n))),
                                batch_size=c.test_batch, shuffle=False,
                                num_workers=0)
            return tr, te
        DT.get_loader = limited
        os.environ['FID_NUM'] = str(args.num)
        os.environ['FID_OUT'] = args.eval_out or os.path.join(OUT, 'recon')
        try:
            eval_JSCC_with_CDDM(cfg, chcfg)
        finally:
            DT.get_loader = orig
    print('stage %s done in %.1f min' % (stage, (time.time() - t0) / 60),
          flush=True)


def _encoder(cfg, ckpt=None):
    enc = JSCC_Encoder(**cfg.encoder_kwargs).cuda().eval()
    if ckpt:
        sd = torch.load(ckpt, map_location='cuda')
        sd = {k[len('encoder.'):] if k.startswith('encoder.') else k: v
              for k, v in sd.items()}
        enc.load_state_dict(sd)
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc


@torch.no_grad()
def cache_latents(cfg):
    """Frozen encoder + (256,256) inputs => cropping is a no-op; cache once."""
    path = os.path.join(os.path.dirname(cfg.encoder_path), 'latents_train.pt')
    if os.path.exists(path):
        return path
    enc = _encoder(cfg, cfg.encoder_path)
    loader, _ = CDDM_TRAIN.get_loader(cfg)
    buf = []
    t0 = time.time()
    for i, (imgs, _) in enumerate(loader):
        buf.append(enc(imgs.cuda()).half().cpu())
        if (i + 1) % 200 == 0:
            print('  cache %d/%d  %.1f min' % (i + 1, len(loader),
                                               (time.time() - t0) / 60),
                  flush=True)
    torch.save(torch.cat(buf), path)
    print('latents cached: %s %s' % (path, tuple(torch.load(path).shape)),
          flush=True)
    return path


def train_chddim_cached(cfg, chcfg):
    """Stage 2 of CDDM, with the frozen encoder applied once up front."""
    from Scheduler import GradualWarmupScheduler
    path = cache_latents(cfg)
    feats = torch.load(path).float()
    N = feats.shape[0]

    chddim = UNet(T=chcfg.T, ch=chcfg.channel, ch_mult=chcfg.channel_mult,
                  attn=chcfg.attn, num_res_blocks=chcfg.num_res_blocks,
                  dropout=chcfg.dropout, input_channel=chcfg.C).cuda()
    if os.path.exists(chcfg.save_path):
        chddim.load_state_dict(torch.load(chcfg.save_path, map_location='cuda'))
        print('resumed %s' % chcfg.save_path, flush=True)
    chddim.train()
    opt = torch.optim.AdamW(chddim.parameters(), lr=chcfg.lr, weight_decay=1e-4)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=chcfg.epoch,
                                                     eta_min=0, last_epoch=-1)
    warm = GradualWarmupScheduler(opt, multiplier=chcfg.multiplier,
                                  warm_epoch=0.1, after_scheduler=cos)
    trainer = DD.ChannelDiffusionTrainer(chddim, chcfg.noise_schedule,
                                         chcfg.re_weight, chcfg.snr_max,
                                         chcfg.snr_min, chcfg.T).cuda()

    B = cfg.CDDM_batch
    g = torch.Generator().manual_seed(0)
    for e in range(chcfg.epoch):
        perm = torch.randperm(N, generator=g)
        tot, nb = 0.0, 0
        for i in range(0, N - B + 1, B):
            x_0 = feats[perm[i:i + B]].cuda()
            pwr = torch.mean(x_0 ** 2) * 2          # their complex_normalize
            y = x_0 / torch.sqrt(pwr)
            h = torch.ones_like(y)
            opt.zero_grad()
            loss = trainer(y, h, cfg.SNRs, channel_type=cfg.channel_type)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(chddim.parameters(), chcfg.grad_clip)
            opt.step()
            tot += loss.item()
            nb += 1
        warm.step()
        if (e + 1) % chcfg.save_model_freq == 0:
            torch.save(chddim.state_dict(), chcfg.save_path)
        if (e + 1) % 10 == 0 or e == 0:
            print('cddm ep %d/%d  loss %.4f' % (e + 1, chcfg.epoch, tot / max(nb, 1)),
                  flush=True)


if __name__ == '__main__':
    main()

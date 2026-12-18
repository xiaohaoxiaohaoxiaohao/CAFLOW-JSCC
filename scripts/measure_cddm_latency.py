"""Decoder-side latency of the CDDM receiver at 1/3072, one image at a time.

Same protocol as scripts/measure_latency_extra.py: batch 1, warmup, median of
N runs with CUDA synchronisation.  A SwinJSCC decoder control is timed in the
same run so the result can be rescaled if the GPU is busy with training.
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import os, sys, time, statistics
import torch

CDDM = os.path.join(ROOT, 'baselines/cddm/CDDM')
sys.path.insert(0, CDDM)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
import Diffusion.Diffusion as DD
from Autoencoder.net.encoder import JSCC_Encoder
from Autoencoder.net.decoder import JSCC_Decoder
from Diffusion.Model import UNet

DEV = 'cuda:0'
EMBED = [128, 192, 256, 320, 320]
DEPTHS = [2, 2, 6, 2, 2]
HEADS = [4, 6, 8, 10, 10]


def timed(fn, warmup=3, runs=15):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts), min(ts)


def main():
    torch.manual_seed(0)
    dc = dict(img_size=(256, 256), embed_dims=EMBED[::-1], depths=DEPTHS[::-1],
              num_heads=HEADS[::-1], C=2, window_size=8, mlp_ratio=4.,
              qkv_bias=True, qk_scale=None, norm_layer=torch.nn.LayerNorm,
              patch_norm=True)
    dec = JSCC_Decoder(**dc).to(DEV).eval()
    unet = UNet(T=1000, ch=32, ch_mult=[1, 2, 2], attn=[1], num_res_blocks=2,
                dropout=0.1, input_channel=2).to(DEV).eval()
    samp = DD.ChannelDiffusionSampler(unet, 1, 10.0, 1e-4, 0.02, 1000).to(DEV)
    t_steps = int(samp.match_snr_t(torch.tensor(10.0)).item()) + 1

    x = torch.rand(1, 3, 256, 256, device=DEV)
    feat = torch.randn(1, 2, 8, 8, device=DEV)
    y = feat / feat.pow(2).mean().sqrt()
    zhat = y[:, :, :4, :] + 1j * y[:, :, 4:, :]
    h = torch.ones_like(zhat)

    print('reverse steps at 10 dB: %d' % t_steps)
    m, lo = timed(lambda: samp(zhat, 10.0, 10.0, h, 'awgn'))
    print('sampler        median %7.1f ms  min %7.1f ms' % (m, lo))
    m, lo = timed(lambda: dec(feat))
    print('decoder        median %7.1f ms  min %7.1f ms' % (m, lo))

    def full():
        out = samp(zhat, 10.0, 10.0, h, 'awgn')      # (1,2,8,8) real
        return dec(out * y.pow(2).mean().sqrt())
    m, lo = timed(full)
    print('receiver full  median %7.1f ms  min %7.1f ms' % (m, lo))
    print('params: unet %.2fM  decoder %.2fM' % (
        sum(p.numel() for p in unet.parameters()) / 1e6,
        sum(p.numel() for p in dec.parameters()) / 1e6))


if __name__ == '__main__':
    main()

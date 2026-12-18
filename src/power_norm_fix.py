"""Freeze the transmitter's per-symbol power normalisation.

Why this exists
---------------
The SwinJSCC encoder ends with

    self.power_norm = nn.BatchNorm1d(channel_uses, affine=False,
                                     track_running_stats=False)

`track_running_stats=False` means BatchNorm never accumulates population
statistics: it normalises by the *current batch* in train AND eval mode. The
128 transmitted symbols for one image therefore depend on which other images
share its batch, and a batch of one raises a shape error.

Measured cost of that dependence on 120 CelebA-HQ test images at SNR = 10 dB:

    batch   2     4     8    16    32
    PSNR 14.50 17.04 17.81 18.21 18.35

a 3.85 dB spread, with batch 1 undefined. The DeepJSCC baseline uses ordinary
BatchNorm with running statistics and is batch-independent, so the asymmetry
also favours this system at large batch and disfavours it at deployment, where
images arrive one at a time.

What the fix is
---------------
Compute the per-symbol mean and variance once over a large calibration set
(the training split), then normalise with those constants. This is exactly what
`track_running_stats=True` would have produced; it is not a retrain and it does
not change any parameter. Two consequences, both measured:

  * the transmitter becomes a per-image function, defined at batch 1;
  * the statistics are estimated from 2000 images instead of 8-32, which is a
    more accurate estimate of the same quantity, so quality goes up.

The patched forward is installed on the live module, so checkpoints stay
bit-compatible: nothing is added to the state dict.

Usage (as a library):
    from power_norm_fix import freeze_power_norm
    freeze_power_norm(ev.jscc)                       # uses the saved file
    freeze_power_norm(ev.jscc, 'foo.pt')             # or an explicit one

Usage (to recompute the statistics):
    python scripts/calibrate_power_norm.py --num 2000
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import os
import types

import torch

ROOT = ROOT
DEFAULT_STATS = os.path.join(ROOT, 'checkpoints_jscc_stats/power_norm_stats.pt')


def _find_power_norm(jscc):
    """Locate the BatchNorm that normalises the transmitted symbols.

    Accepts either SpatialLatentJSCC (the wrapper used by the evaluator) or the
    inner SwinJSCC, and walks one level down if needed.
    """
    for cand in (jscc, getattr(jscc, 'jscc', None),
                 getattr(getattr(jscc, 'jscc', None), 'encoder', None),
                 getattr(jscc, 'encoder', None)):
        if cand is None:
            continue
        pn = getattr(cand, 'power_norm', None)
        if pn is not None:
            return pn
    raise AttributeError('no power_norm found on %r' % type(jscc).__name__)


def freeze_power_norm(jscc, stats_path=DEFAULT_STATS, eps=1e-5, verbose=True):
    """Replace the batch-dependent normalisation with fixed statistics.

    Returns the statistics used, so a caller can log them.
    """
    if not os.path.exists(stats_path):
        raise FileNotFoundError(
            '%s not found; run scripts/calibrate_power_norm.py first' % stats_path)
    blob = torch.load(stats_path, map_location='cpu', weights_only=False)
    mu = blob['mean'].float()
    var = blob['var'].float()

    pn = _find_power_norm(jscc)

    def forward(self, x):
        return (x - mu.to(x.device)) / torch.sqrt(var.to(x.device) + eps)

    pn.forward = types.MethodType(forward, pn)
    if verbose:
        print('  [power_norm] frozen at %s (%d symbols, from %d images)'
              % (os.path.basename(stats_path), mu.numel(), blob.get('n', -1)))
    return mu, var, blob.get('n', -1)


def fix_transmit_power(jscc, signal_power=1.0, eps=1e-8, verbose=True):
    """Make the channel's noise level independent of the batch.

    AWGNChannel derives the noise power from `z.pow(2).mean()` over the whole
    batch, so the SNR a given image experiences depends on which images share
    its batch. After freeze_power_norm the transmitted symbols have unit
    variance per symbol by construction, so the mean symbol energy is 1 and can
    be used as a constant. This is the batch-average power constraint of
    training, evaluated in the limit where the average is taken over the
    calibration set rather than over whatever arrives together.

    Returns the power used.
    """
    chan = getattr(getattr(jscc, 'jscc', jscc), 'channel', None)
    if chan is None:
        raise AttributeError('no channel found on %r' % type(jscc).__name__)

    def forward(self, z, snr_db):
        if isinstance(snr_db, (int, float)):
            snr_db = torch.tensor([snr_db], device=z.device, dtype=z.dtype)
        elif isinstance(snr_db, torch.Tensor) and snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0)
        noise_power = signal_power / (10.0 ** (snr_db / 10.0) + eps)
        while noise_power.dim() < z.dim():
            noise_power = noise_power.unsqueeze(-1)
        return z + torch.randn_like(z) * torch.sqrt(noise_power)

    chan.forward = types.MethodType(forward, chan)
    if verbose:
        print('  [channel] transmit power fixed at %.3f (batch-independent)'
              % signal_power)
    return signal_power

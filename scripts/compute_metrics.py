"""Unified metric computation for all comparison algorithms.
Input tensors in [-1, 1] range, batch [B, 3, H, W].
Returns dict: psnr (255-domain, LDSC convention), ssim, ms_ssim, lpips (alex),
clip_score.

ms_ssim added 2026-10-10: it is used by 4 of the 6 semantic-communication papers
surveyed (and is native to SwinJSCC/CDDM/DiffJSCC), so it belongs in the shared
set rather than being recomputed ad hoc. Same module, same range convention as
the rest -- data_range=2.0 because the inputs are [-1,1].
"""
import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import sys
sys.path.insert(0, os.path.join(ROOT, 'src'))
import torch
import torch.nn.functional as F
from eval_vae import compute_psnr, compute_ssim
from clip_extractor import CLIPViTB32Extractor
from pytorch_msssim import ms_ssim as _ms_ssim_fn

_LPIPS = None
_CLIP = None


def get_lpips():
    global _LPIPS
    if _LPIPS is None:
        import lpips
        _LPIPS = lpips.LPIPS(net='alex')
        _LPIPS.eval()
    return _LPIPS


def get_clip(device):
    global _CLIP
    if _CLIP is None:
        _CLIP = CLIPViTB32Extractor(freeze_clip=True, device=device)
        _CLIP.eval()
    return _CLIP


def compute_all_metrics(x, x_hat, device='cuda:0', with_clip=True):
    """x, x_hat: [B,3,H,W] in [-1,1]. Returns dict of batch-mean metrics."""
    lpips_model = get_lpips().to(device)
    x_c, xh_c = x.to(device), x_hat.to(device)
    out = {
        'psnr': compute_psnr(x_c, xh_c),
        'ssim': compute_ssim(x_c, xh_c),
        'ms_ssim': float(_ms_ssim_fn(x_c, xh_c, data_range=2.0,
                                     size_average=True).item()),
        'lpips': lpips_model(x_c, xh_c).mean().item(),
    }
    if with_clip:
        clip_ext = get_clip(device)
        e_orig = clip_ext.encode_for_verification(x_c)
        e_rec = clip_ext.encode_for_verification(xh_c)
        out['clip_score'] = (e_orig * e_rec).sum(dim=-1).mean().item()
    return out

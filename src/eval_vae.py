"""
Evaluation Script for LDSC v3 — VAE Latent Space Flow Matching.

Evaluates trained VAE-based checkpoints at specified SNR points.
Reports metrics after VAE.decode() in pixel space.

Metrics:
  - PSNR (dB) — pixel-level reconstruction quality
  - SSIM — structural similarity
  - LPIPS — learned perceptual similarity
  - Latent cosine similarity — ẑ₀ vs z_0

Usage:
    python src/eval_vae.py --checkpoint checkpoints_vae/model_vae_020000.pt \
        --data_dir $LDSC_DATA/splits/celeba_hq_256/test \
        --snr=-5,0,5,10,15,20,25 --gpu 0
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import os, sys, argparse, yaml, json, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vae_wrapper import VAEWrapper
from jscc import JSCCCodec
from diffusion_dit_latent import DiTModelLatent
from flow_matching import FlowMatching, snr_to_anchor_time
from train_ldsc_vae import SpatialLatentJSCC, jscc_kwargs_from_config


# ================================================================
#  Metrics
# ================================================================

def compute_psnr(x, x_hat):
    """Compute PSNR in dB. Input range [-1, 1]."""
    mse = F.mse_loss(x_hat, x).item()
    if mse < 1e-10:
        return 50.0
    val = 20 * np.log10(2.0 / np.sqrt(max(mse, 1e-10)))
    return max(0.0, min(60.0, val))  # clamp to [0, 60]


def compute_ssim(x, x_hat, data_range=2.0):
    """Compute SSIM (skimage) or fallback to cosine similarity."""
    try:
        from skimage.metrics import structural_similarity as ssim
        x_np = x.detach().cpu().numpy().transpose(0, 2, 3, 1)  # [B, H, W, 3]
        x_hat_np = x_hat.detach().cpu().numpy().transpose(0, 2, 3, 1)

        ssim_vals = []
        for i in range(x_np.shape[0]):
            ssim_val = ssim(
                x_np[i], x_hat_np[i],
                data_range=data_range, channel_axis=-1,
            )
            ssim_vals.append(ssim_val)
        return np.mean(ssim_vals)
    except ImportError:
        # skimage not available → return NaN
        return float('nan')


def compute_lpips(x, x_hat):
    """Compute LPIPS if available."""
    try:
        import lpips
        if not hasattr(compute_lpips, 'lpips_fn'):
            compute_lpips.lpips_fn = lpips.LPIPS(net='alex').to(x.device)
        with torch.no_grad():
            val = compute_lpips.lpips_fn(x, x_hat).mean().item()
        return val
    except ImportError:
        return float('nan')


def compute_ms_ssim(x, x_hat):
    """MS-SSIM. Inputs in [-1,1] -> data_range=2.0 (the convention this file
    uses for compute_ssim too). Added 2026-10-10: 4 of the 6 surveyed
    semantic-communication papers report MS-SSIM."""
    try:
        from pytorch_msssim import ms_ssim
        with torch.no_grad():
            return float(ms_ssim(x, x_hat, data_range=2.0,
                                 size_average=True).item())
    except ImportError:
        return float('nan')


# ================================================================
#  Evaluator
# ================================================================

class VAEEvaluator:
    """Evaluator for VAE-based LDSC checkpoint."""

    def __init__(self, checkpoint_path, config, device="cuda:0", decoder_ckpt=None,
                 joint_ckpt=None):
        self.device = device
        self.config = config

        # Load VAE. decoder_ckpt swaps in a decoder adapted to corrupted
        # latents (see src/vae_wrapper.py); the encoder stays frozen either way.
        vae_cfg = config.get("vae", {})
        self.vae = VAEWrapper(
            device=device,
            model_id=vae_cfg.get("model_id", "stabilityai/sd-vae-ft-mse"),
            decoder_ckpt=decoder_ckpt or vae_cfg.get("decoder_ckpt"),
        )

        # Build and load JSCC (2D spatial preserving).
        #
        # The capacity fix (2026-10-13) made jscc_* config keys take effect, which
        # changed the encoder from SwinJSCC's defaults (5.62M) to the configured
        # size (33.54M). Checkpoints trained BEFORE that fix therefore no longer
        # match a config-driven build. Load by trying the configured
        # architecture first and falling back to the defaults, so old and new
        # checkpoints both load without the caller having to know which is which.
        _ckpt_sd = torch.load(checkpoint_path, map_location='cpu')
        _jscc_sd = _ckpt_sd["jscc"]
        _cands = [("config", jscc_kwargs_from_config(config)),
                  ("defaults", {})]
        self.jscc = None
        for _name, _kw in _cands:
            _j = SpatialLatentJSCC(
                in_channels=4, latent_spatial=32,
                channel_uses=config["channel_uses"],
                jscc_type=config.get("jscc_type", "swin"),
                **_kw,
            ).to(device)
            try:
                _j.load_state_dict(_jscc_sd)
            except RuntimeError:
                continue
            _n = sum(p.numel() for p in _j.parameters())
            print("  [jscc] loaded with %s architecture (%.2fM params)" % (_name, _n / 1e6))
            self.jscc = _j
            break
        if self.jscc is None:
            raise RuntimeError("no JSCC architecture matches %s" % checkpoint_path)

        # Build and load DiT
        dit_cfg = config.get("dit", {})
        self.model = DiTModelLatent(
            latent_size=32, in_channels=4,
            patch_size=dit_cfg.get("patch_size", 2),
            hidden_size=dit_cfg.get("hidden_size", 512),
            depth=dit_cfg.get("depth", 14),
            num_heads=dit_cfg.get("num_heads", 8),
            mlp_ratio=dit_cfg.get("mlp_ratio", 4.0),
            snr_cond=True,
        ).to(device)

        # Load checkpoint
        self._load(checkpoint_path)

        # Optional: a joint (DiT + decoder) fine-tune, written by
        # scripts/finetune_joint.py. It carries both parts of the adapted pair,
        # because adapting the decoder alone left end-to-end PSNR unmoved --
        # the DiT had been co-trained around the stock decoder and had to be
        # re-coupled with the new one. The JSCC is deliberately NOT in this
        # checkpoint: it stays frozen, which is what keeps this different from
        # jointly retraining the whole VAE as LF does.
        self.joint_ckpt = joint_ckpt
        if joint_ckpt:
            _jc = torch.load(joint_ckpt, map_location=device, weights_only=False)
            if "model" in _jc:
                self.model.load_state_dict(_jc["model"])
            if "decoder" in _jc:
                self.vae.vae.decoder.load_state_dict(_jc["decoder"])
            if "post_quant_conv" in _jc:
                self.vae.vae.post_quant_conv.load_state_dict(_jc["post_quant_conv"])
            print("  [joint] DiT + decoder adapted from %s (steps=%s)"
                  % (os.path.basename(joint_ckpt), _jc.get("steps", "?")))

        # Flow matching
        self.flow = FlowMatching(num_timesteps=1000)
        self.model.eval()
        # The JSCC contains BatchNorm. Leaving it in training mode makes the
        # decoder normalise by each evaluation batch's own statistics, so the
        # result depends on batch composition -- and crashes outright at batch
        # size 1. Measured at batch 20 the difference is 0.03 dB / 0.0006 LPIPS,
        # i.e. the reported numbers stand, but eval mode is the deployed
        # behaviour and is what should be measured.
        try:
            self.jscc.eval()
        except AttributeError:
            pass
        try:
            self.vae.vae.eval()
        except AttributeError:
            pass

        # Anchor calibration -- MUST match the trainer (config["anchor"]).
        # 'channel' reproduces the historical anchor from channel SNR alone;
        # 'effective' additionally counts the JSCC's compression distortion.
        _anc = config.get("anchor", {}) or {}
        _mode = _anc.get("mode", "channel")
        if _mode == "effective":
            self.anchor_sigma_c2 = float(_anc.get("sigma_c2", 0.0))
            self.anchor_signal_power = float(_anc.get("signal_power", 1.0))
            print("  [anchor] mode=effective  sigma_c2=%.4f signal_power=%.4f"
                  % (self.anchor_sigma_c2, self.anchor_signal_power))
        else:
            self.anchor_sigma_c2 = 0.0
            self.anchor_signal_power = 1.0
            print("  [anchor] mode=channel (historical)")

        # ODE sampling. The config has declared heun/20 all along but inference
        # only ever took one Euler step; multi-step was measured to trade PSNR
        # for LPIPS (see reconstruct_latent). Default stays at 1 so every
        # historical number remains reproducible.
        _flow = config.get("flow", {}) or {}
        self.ode_steps = int(_flow.get("ode_steps", 1))
        self.ode_method = str(_flow.get("ode_method", "euler"))
        # Must match src/train_ldsc_vae.py: a model trained with the timestep
        # embedding frozen has to be evaluated with it frozen too, otherwise
        # the network sees a conditioning it never trained on.
        self.const_t_idx = _flow.get("const_t_idx", None)
        # Must match the trainer: the "path" scheme trains without z_cond (see
        # the note in train_ldsc_vae.py -- conditioning on the anchor would let
        # the network invert the interpolant instead of learning a field).
        self.flow_scheme = _flow.get("scheme", "point")
        # Optional correction-scale table, fitted on the training split by
        # scripts/calibrate_refiner_scale.py. The delivered refiner over-
        # corrects: Stage 3's perceptual objective pushed it past the
        # conditional mean it was originally fitted to, and the optimal
        # multiplier falls from ~0.8 at -5 dB to ~0.25 at 20 dB. Applying it
        # raises PSNR by 0.184 dB averaged over SNR with LPIPS unchanged
        # (fitted on train, verified on test). Empty = off, which reproduces
        # every number reported before 2026-10-21.
        self.scale_table = {float(k): float(v) for k, v in
                            (_flow.get("scale_table") or {}).items()}
        print("  [ode] steps=%d method=%s  const_t_idx=%s"
              % (self.ode_steps, self.ode_method, self.const_t_idx))

    def _load(self, checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.jscc.load_state_dict(ckpt["jscc"])
        self.model.load_state_dict(ckpt["diffusion_model"])
        if "step" in ckpt:
            self.step = ckpt["step"]
        print(f"Loaded checkpoint: {checkpoint_path} (step {getattr(self, 'step', 0)})")

    @torch.no_grad()
    def scale(self, snr_db):
        """Correction multiplier for this SNR (1.0 when the table is empty)."""
        if not self.scale_table:
            return 1.0
        s = float(snr_db) if not torch.is_tensor(snr_db)             else float(snr_db.reshape(-1)[0])
        ks = sorted(self.scale_table)
        if s <= ks[0]:
            return self.scale_table[ks[0]]
        if s >= ks[-1]:
            return self.scale_table[ks[-1]]
        for a, b in zip(ks, ks[1:]):
            if a <= s <= b:
                w = (s - a) / (b - a)
                return self.scale_table[a] * (1 - w) + self.scale_table[b] * w
        return 1.0

    def _t_index(self, t, B, device):
        """Timestep-embedding index, honouring flow.const_t_idx.

        When const_t_idx is set the DiT is given no flow-time information, so
        the model must condition on snr_db alone. Set in both the trainer and
        here, from the same config key, so train and inference cannot drift.
        """
        if self.const_t_idx is not None:
            return torch.full((B,), int(self.const_t_idx), device=device,
                              dtype=torch.long)
        return self.flow._t_to_index(t)

    def reconstruct_latent(self, z_hat, snr_db, steps=None, method=None):
        """Anchored reconstruction, single-step (historical) or multi-step ODE.

        z_hat IS the flow state at t = t_anchor. From there, integrate the
        learned velocity field forward to t=1.

        steps=1 (the default, and what every earlier number in this project was
        measured with) reproduces the historical path bit-for-bit:
          z0_hat = z_hat + (1-t)·v_theta(z_hat, t, snr, z_cond=z_hat)

        steps>1 integrates the same field over the interval [t_anchor, 1]. This
        was measured (scripts/probe_multistep_sampling.py) to leave PSNR flat to
        slightly worse while improving LPIPS, the more so at low SNR:
          -5 dB: 0.7029 -> 0.5904 (-16.0%)
           0 dB: 0.6263 -> 0.5418 (-13.5%)
          10 dB: 0.5288 -> 0.4937 ( -6.6%)
        so it trades pixel fidelity for perceptual quality, which is the trade
        this project now wants.

        t_anchor comes from self.anchor_* which is read from the same
        config["anchor"] block the trainer uses, so training and inference
        cannot drift apart.

        Args:
            z_hat:  [B, 4, 32, 32] received (corrupted) latent
            snr_db: scalar SNR in dB
            steps:  integration steps; default self.ode_steps
            method: 'euler' or 'heun'; default self.ode_method
        """
        B, device = z_hat.shape[0], z_hat.device
        t_anchor = snr_to_anchor_time(snr_db, self.anchor_sigma_c2,
                                      self.anchor_signal_power)
        t0 = float(t_anchor.reshape(-1)[0]) if torch.is_tensor(t_anchor) \
            else float(t_anchor)

        n_steps = int(self.ode_steps if steps is None else steps)
        meth = (method or self.ode_method).lower()

        if n_steps <= 1:
            t_idx = self._t_index(torch.full((B,), t0, device=device), B, device)
            zc = None if self.flow_scheme == "path" else z_hat
            v_pred = self.model(z_hat, t_idx, snr_db=snr_db, z_cond=zc)
            return z_hat + self.scale(snr_db) * (1.0 - t0) * v_pred

        ts = torch.linspace(t0, 1.0, n_steps + 1, device=device)
        z = z_hat
        for i in range(n_steps):
            tc, tn = ts[i], ts[i + 1]
            dt = tn - tc
            zc = None if self.flow_scheme == "path" else z_hat
            v = self.model(z, self._t_index(tc.expand(B), B, device),
                           snr_db=snr_db, z_cond=zc)
            if meth == 'heun':
                zp = z + dt * v
                v2 = self.model(zp, self._t_index(tn.expand(B), B, device),
                                snr_db=snr_db, z_cond=z_hat)
                z = z + dt * 0.5 * (v + v2)
            else:
                z = z + dt * v
        return z

    @torch.no_grad()
    def evaluate_snr(self, x, snr_db):
        """Evaluate reconstruction at a single SNR point.

        Args:
            x: [B, 3, 256, 256] clean images
            snr_db: scalar SNR in dB

        Returns:
            dict with reconstruction metrics + images
        """
        B = x.shape[0]

        # ---- Encode ----
        z_0 = self.vae.encode(x)  # [B, 4, 32, 32]

        # ---- JSCC ----
        z_hat = self.jscc(z_0, snr_db)

        # ---- VAE flow matching denoising (z_hat → z_recon) ----
        z_rec = self.reconstruct_latent(z_hat, snr_db)

        # ---- Decode to pixel ----
        x_hat_raw = self.vae.decode(z_hat)    # JSCC only (direct latent decode)
        x_hat_rec = self.vae.decode(z_rec)    # JSCC + flow matching denoising

        # ---- Metrics (pixel space) ----
        psnr_rec = compute_psnr(x, x_hat_rec)
        ssim_rec = compute_ssim(x, x_hat_rec)
        lpips_rec = compute_lpips(x, x_hat_rec)

        psnr_raw = compute_psnr(x, x_hat_raw)
        ssim_raw = compute_ssim(x, x_hat_raw)

        # ---- Latent metrics ----
        z_sim_before = F.cosine_similarity(z_hat.reshape(B, -1), z_0.reshape(B, -1), dim=-1)
        z_sim_after = F.cosine_similarity(z_rec.reshape(B, -1), z_0.reshape(B, -1), dim=-1)
        z_mse_before = F.mse_loss(z_hat, z_0).item()
        z_mse_after = F.mse_loss(z_rec, z_0).item()

        return {
            "snr_db": snr_db,
            "psnr_raw": psnr_raw,
            "psnr_rec": psnr_rec,
            "ssim_raw": ssim_raw,
            "ssim_rec": ssim_rec,
            "lpips_rec": lpips_rec,
            "z_sim_before": z_sim_before.mean().item(),
            "z_sim_after": z_sim_after.mean().item(),
            "z_mse_before": z_mse_before,
            "z_mse_after": z_mse_after,
            "x_hat_raw": x_hat_raw,
            "x_hat_rec": x_hat_rec,
            "z_0": z_0,
            "z_hat": z_hat,
            "z_rec": z_rec,
        }

    @torch.no_grad()
    def full_evaluation(self, dataloader, snr_values, num_batches=50):
        """Evaluate across multiple SNR points.

        VAE encode is cached per batch to avoid redundant forward passes.

        Args:
            dataloader: data iterator
            snr_values: list of SNR dB values
            num_batches: batches to average (default 50 = 400 images at bs=8)

        Returns:
            dict with SNR-wise metrics
        """
        results = {snr: [] for snr in snr_values}

        for batch_idx, (x, _) in enumerate(dataloader):
            if batch_idx >= num_batches:
                break
            x = x.to(self.device)

            # Single VAE encode per batch (shared across all SNRs)
            z_0 = self.vae.encode(x)

            for snr in snr_values:
                # JSCC + reconstruction for this SNR
                z_hat = self.jscc(z_0, snr)
                z_rec = self.reconstruct_latent(z_hat, snr)

                # Decode to pixel
                x_hat_raw = self.vae.decode(z_hat)
                x_hat_rec = self.vae.decode(z_rec)

                # Metrics
                psnr_rec = compute_psnr(x, x_hat_rec)
                ssim_rec = compute_ssim(x, x_hat_rec)
                ms_ssim_rec = compute_ms_ssim(x, x_hat_rec)
                lpips_rec = compute_lpips(x, x_hat_rec)
                psnr_raw = compute_psnr(x, x_hat_raw)
                ssim_raw = compute_ssim(x, x_hat_raw)

                B = x.shape[0]
                z_sim_before = F.cosine_similarity(z_hat.reshape(B, -1), z_0.reshape(B, -1), dim=-1)
                z_sim_after = F.cosine_similarity(z_rec.reshape(B, -1), z_0.reshape(B, -1), dim=-1)
                z_mse_before = F.mse_loss(z_hat, z_0).item()
                z_mse_after = F.mse_loss(z_rec, z_0).item()

                metrics = {
                    "snr_db": snr,
                    "psnr_raw": psnr_raw, "psnr_rec": psnr_rec,
                    "ssim_raw": ssim_raw, "ssim_rec": ssim_rec,
                    "ms_ssim_rec": ms_ssim_rec,
                    "lpips_rec": lpips_rec,
                    "z_sim_before": z_sim_before.mean().item(),
                    "z_sim_after": z_sim_after.mean().item(),
                    "z_mse_before": z_mse_before,
                    "z_mse_after": z_mse_after,
                }
                results[snr].append(metrics)

            if (batch_idx + 1) % 10 == 0:
                # flush: without it this line sits in an 8 KB block buffer when
                # stdout is redirected, so a 2.5-hour run looks hung for its
                # entire duration. Progress must be observable.
                print(f"  Batch {batch_idx + 1}/{num_batches}", flush=True)

        # Aggregate
        summary = {}
        for snr in snr_values:
            metrics_list = results[snr]
            summary[snr] = {
                "psnr_raw": np.mean([m["psnr_raw"] for m in metrics_list]),
                "psnr_rec": np.mean([m["psnr_rec"] for m in metrics_list]),
                "ssim_raw": np.mean([m["ssim_raw"] for m in metrics_list]),
                "ssim_rec": np.mean([m["ssim_rec"] for m in metrics_list]),
                "ms_ssim_rec": np.nanmean([m["ms_ssim_rec"] for m in metrics_list]),
                "lpips_rec": np.nanmean([m["lpips_rec"] for m in metrics_list]),
                "z_sim_before": np.mean([m["z_sim_before"] for m in metrics_list]),
                "z_sim_after": np.mean([m["z_sim_after"] for m in metrics_list]),
                "z_mse_before": np.mean([m["z_mse_before"] for m in metrics_list]),
                "z_mse_after": np.mean([m["z_mse_after"] for m in metrics_list]),
            }

        return summary

    def save_comparison_plot(self, dataloader, snr_values, output_dir):
        """Generate side-by-side comparison images."""
        x, _ = next(iter(dataloader))
        x = x[:4].to(self.device)

        rows = [x.cpu()]
        labels = ["Original"]

        for snr in snr_values:
            metrics = self.evaluate_snr(x, snr)
            rows.append(metrics["x_hat_raw"].cpu())
            rows.append(metrics["x_hat_rec"].cpu())
            labels.append(f"Raw JSCC (SNR={snr}dB)")
            labels.append(f"Denoised (SNR={snr}dB)")

        grid = torch.cat(rows, dim=0)
        save_image(
            grid,
            os.path.join(output_dir, f"vae_comparison_all_snr.png"),
            nrow=4, normalize=True, value_range=(-1, 1),
        )
        print(f"Saved comparison plot to {output_dir}/vae_comparison_all_snr.png")


def get_celeba_dataloader(data_dir, image_size, batch_size, num_workers=0, limit=None):
    """Load CelebA-HQ dataset."""
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    if limit:
        dataset = Subset(dataset, range(min(limit, len(dataset))))
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True, pin_memory=True
    )
    print(f"Eval dataset: {len(dataset)} images, {len(dataloader)} batches")
    return dataloader


# ================================================================
#  Main
# ================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate LDSC v3 — VAE Latent Flow Matching")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--config", type=str,
                        default=os.path.join(project_root, "configs/vae_default.yaml"))
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--snr", type=str, default="-5,0,5,10,15,20,25",
                        help="Comma-separated SNR values (dB)")
    parser.add_argument("--num_batches", type=int, default=50,
                        help="Batches to average (default: 50 = 400 images)")
    parser.add_argument("--save_images", action="store_true",
                        help="Save comparison images")
    parser.add_argument("--out_csv", type=str, default=None,
                        help="Where to write the metrics CSV. Defaults to "
                             "<checkpoint_dir>/metrics.csv. It used to be "
                             "hardcoded to checkpoints_vae/metrics_vae.csv, which "
                             "silently overwrote an unrelated run's results.")
    parser.add_argument("--decoder_ckpt", type=str, default=None,
                        help="Optional adapted VAE decoder (from "
                             "scripts/finetune_vae_decoder_robust.py). The encoder "
                             "stays frozen; only the decoder is swapped.")
    parser.add_argument("--joint_ckpt", type=str, default=None,
                        help="Optional joint DiT+decoder fine-tune (from "
                             "scripts/finetune_joint.py). JSCC stays frozen.")
    parser.add_argument("--ode_steps", type=int, default=None,
                        help="Integration steps from the anchor to t=1. 1 = the "
                             "historical single Euler step. More steps trade "
                             "PSNR for LPIPS (measured: -0.05 dB / -6.6% LPIPS "
                             "at 10 dB, -0.09 dB / -16.0% at -5 dB).")
    parser.add_argument("--ode_method", type=str, default=None,
                        choices=["euler", "heun"])
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    device = f"cuda:{args.gpu}"
    snr_values = [float(s) for s in args.snr.split(",")]

    # Data
    dataloader = get_celeba_dataloader(
        args.data_dir, image_size=256,
        batch_size=8,
    )

    # Evaluator
    evaluator = VAEEvaluator(args.checkpoint, config, device=device,
                             decoder_ckpt=args.decoder_ckpt,
                             joint_ckpt=args.joint_ckpt)
    if args.ode_steps is not None:
        evaluator.ode_steps = int(args.ode_steps)
    if args.ode_method is not None:
        evaluator.ode_method = args.ode_method
    print("  [ode] using steps=%d method=%s" % (evaluator.ode_steps, evaluator.ode_method))

    # Evaluate
    print(f"\nEvaluating at SNR points: {snr_values}")
    print(f"Using {args.num_batches} batches ({args.num_batches * 8} images)...")
    summary = evaluator.full_evaluation(dataloader, snr_values,
                                        num_batches=args.num_batches)

    # Print results
    print(f"\n{'SNR (dB)':>8} | {'PSNR(raw)':>9} {'PSNR(rec)':>9} {'SSIM(raw)':>8} "
          f"{'SSIM(rec)':>8} {'MS-SSIM':>8} {'LPIPS':>6} | {'z_sim→':>8}")
    print(f"{'-'*70}")
    for snr in snr_values:
        s = summary[snr]
        print(f"{snr:>8.0f} | {s['psnr_raw']:>9.2f} {s['psnr_rec']:>9.2f} "
              f"{s['ssim_raw']:>8.4f} {s['ssim_rec']:>8.4f} "
              f"{s['ms_ssim_rec']:>8.4f} {s['lpips_rec']:>6.4f} | "
              f"{s['z_sim_before']:>7.3f} → {s['z_sim_after']:>7.3f}")

    # Save metrics -- next to the checkpoint it describes, never over a
    # different run's file.
    metrics_path = args.out_csv or os.path.join(
        os.path.dirname(os.path.abspath(args.checkpoint)), "metrics.csv")
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
    header = ("snr,psnr_raw,psnr_rec,ssim_raw,ssim_rec,ms_ssim_rec,"
              "lpips_rec,z_sim_before,z_sim_after")
    with open(metrics_path, "w") as f:
        f.write(header + "\n")
        for snr in snr_values:
            s = summary[snr]
            line = (f"{snr},{s['psnr_raw']:.2f},{s['psnr_rec']:.2f},"
                    f"{s['ssim_raw']:.4f},{s['ssim_rec']:.4f},"
                    f"{s['ms_ssim_rec']:.4f},{s['lpips_rec']:.4f},"
                    f"{s['z_sim_before']:.3f},{s['z_sim_after']:.3f}")
            f.write(line + "\n")
    print(f"\nMetrics saved to {metrics_path}")

    # Save images
    if args.save_images:
        output_dir = os.path.dirname(args.checkpoint)
        evaluator.save_comparison_plot(dataloader, snr_values, output_dir)

    print("\nEvaluation complete!")


if __name__ == "__main__":
    main()

"""
End-to-End Training Script for LDSC v2.1 — Physical-Anchored Residual Prediction.

Architecture:
  Image → VAE.encode → z_0 [4,32,32] → JSCC → z_hat (corrupted)
    → DiT residual denoising in latent space → ẑ₀ → VAE.decode → Image

DSC v2.1 theoretical core (Channel-Flow Isomorphism, v2.0 verified):
  AWGN channel p(z_hat|z_0) = N(z_0, (1/γ)I) is statistically isomorphic to the
  OT-CFM scaled flow state when t = t_match = √γ/(1+√γ), γ = 10^(SNR_dB/10).
  ⇒ Anchor the channel output DIRECTLY as z_t (NO extra Gaussian noise).
    Training and inference are EXACTLY identical:
      z_t  = z_hat          (anchored channel output)
      t    = t_match(snr)   (deterministic from SNR)
      Δ_true = z_0 - z_t    (residual target, t-independent stable scale)
      ẑ₀   = z_hat + Δ_θ    (single-step residual reconstruction)

v2.1 changes (round-2 experiment diagnosis):
  - Residual prediction instead of velocity (stable loss scale)
  - Two-stage training: Stage 1 JSCC-only pretraining (DiT frozen),
    Stage 2 joint training with λ_jscc = 0.5

Training loss:
  Stage 1: L = MSE(z_0, z_hat) [JSCC only]
  Stage 2: L = MSE(Δ_pred, z_0 - z_hat) [residual] + λ · MSE(z_0, z_hat) [JSCC]

Usage:
    python src/train_ldsc_vae.py --data_dir $LDSC_DATA/splits/celeba_hq_256/train --gpu 0
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import os, sys, argparse, time, yaml, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vae_wrapper import VAEWrapper
from jscc import JSCCCodec
from jscc_transformer import TransformerJSCC
from swin_jscc import SwinJSCC
from diffusion_dit_latent import DiTModelLatent
from flow_matching import FlowMatching, snr_to_anchor_time
from nn_utils import update_ema


# ================================================================
#  Latent JSCC with Projection
# ================================================================

def jscc_kwargs_from_config(config):
    """Map the flat jscc_* config keys onto the per-stage tuples SwinJSCC wants.

    Why this exists (found 2026-10-13): both call sites -- here and in
    src/eval_vae.py -- constructed SpatialLatentJSCC WITHOUT passing
    jscc_kwargs, so SwinJSCC always fell back to its defaults
    (embed_dim=96, depths=(2,2), num_heads=(4,6)) and the config values
    jscc_hidden_dim=256 / jscc_num_layers=3 / jscc_num_heads=4 were silently
    ignored. The encoder that actually trained was therefore 5.62M parameters
    where the config asked for 33.54M -- 1/6 of the intended capacity, and
    about 1/6 of the DeepJSCC baseline (33.8M) it is compared against.

    Mapping: SwinJSCC takes one entry per stage, and its default
    window_size=(8,8) fixes the stage count at 2, so the scalar
    jscc_num_layers becomes (n, n) rather than a stage count.

    Returns a dict to splat into SpatialLatentJSCC(**kw).
    """
    t = config.get("jscc_type", "swin")
    out = {}
    hd = config.get("jscc_hidden_dim")
    nl = config.get("jscc_num_layers")
    nh = config.get("jscc_num_heads")
    if t == "swin":
        if hd is not None:
            out["embed_dim"] = int(hd)
        if nl is not None:
            out["depths"] = (int(nl), int(nl))
        if nh is not None:
            out["num_heads"] = (int(nh), int(nh))
    elif t == "transformer":
        if hd is not None:
            out["hidden_dim"] = int(hd)
        if nl is not None:
            out["num_layers"] = int(nl)
        if nh is not None:
            out["num_heads"] = int(nh)
    return out


class SpatialLatentJSCC(nn.Module):
    """VAE latent JSCC that preserves 2D spatial structure.

    Unlike the old LatentJSCC which flattened [B,4,32,32] into [B,4096],
    this module passes the latent directly as a 2D grid to SwinJSCC,
    preserving spatial locality for window-based attention.

    The VAE latent is [B, 4, 32, 32] = 4096-dim.
    This module:
      1. Passes [B, 4, 32, 32] directly to SwinJSCC (no flatten/projection)
      2. SwinJSCC does Conv2d patch embedding preserving 2D structure
      3. Returns [B, 4, 32, 32] channel-corrupted latent

    This allows full utilization of Swin's window-based attention on
    the actual 2D spatial layout of the VAE latent.
    """

    def __init__(self, in_channels=4, latent_spatial=32, channel_uses=128,
                 jscc_type="swin", **jscc_kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.latent_spatial = latent_spatial
        self.latent_dim = in_channels * latent_spatial * latent_spatial  # 4096

        # JSCC codec (2D spatial preserving)
        if jscc_type == "swin":
            self.jscc = SwinJSCC(
                in_channels=in_channels, channel_uses=channel_uses,
                **{k: jscc_kwargs.get(k) for k in
                   ['embed_dim', 'depths', 'num_heads', 'window_size'] if k in jscc_kwargs}
            )
        elif jscc_type == "transformer":
            # Transformer JSCC still needs 1D input — use projection
            self.jscc = TransformerJSCC(
                token_dim=self.latent_dim, channel_uses=channel_uses,
                **{k: jscc_kwargs.get(k) for k in
                   ['hidden_dim', 'num_layers', 'num_heads'] if k in jscc_kwargs}
            )
        else:
            # CNN JSCC also needs 1D input — use projection
            self.jscc = JSCCCodec(
                token_dim=self.latent_dim, channel_uses=channel_uses,
            )

    def forward(self, z, snr_db, snr_rx=None):
        """Encode/transmit/decode latent through JSCC preserving 2D structure.

        Args:
            z:     [B, 4, 32, 32] clean latent
            snr_db: [B] or scalar channel SNR
            snr_rx: optional receiver-side SNR estimate (see SwinJSCC.forward);
                    the channel and the transmitter still use snr_db.

        Returns:
            z_hat: [B, 4, 32, 32] channel-corrupted latent
        """
        # For SwinJSCC: pass directly as 2D [B, 4, 32, 32]
        # For CNN/Transformer JSCC: flatten to 1D
        if hasattr(self.jscc, 'encoder') and hasattr(self.jscc.encoder, 'grid_h'):
            z_hat = self.jscc(z, snr_db, snr_rx=snr_rx)  # Swin: preserves 2D
        else:
            B = z.shape[0]
            z_flat = z.reshape(B, self.latent_dim)  # [B, 4096]
            z_hat_flat = self.jscc(z_flat, snr_db)    # [B, 4096]
            z_hat = z_hat_flat.reshape(B, self.in_channels, self.latent_spatial, self.latent_spatial)
        return z_hat


# ================================================================
#  Low-Dim Projection Latent JSCC (Direction 1)
# ================================================================

class LowDimLatentJSCC(nn.Module):
    """Latent JSCC with a learnable low-dimensional projection (Direction 1).

    The VAE latent [B,4,32,32]=4096-dim is FIRST projected to a compact k-dim
    representation (k=256, matching the PCA-verified VAE-decode ceiling of
    23.68 dB), reshaped to a 2D grid [B, C_p, H_p, W_p] with
    C_p*H_p*W_p = k, then encoded by SwinJSCC into 128 channel symbols
    (k/128 compression = 2x for k=256, vs 32x for the raw 4096-dim latent in
    j03). A learned proj_up maps the decoded compact latent back to
    [B,4,32,32] for DiT denoising and VAE decode.

    Rationale: the 18.4 dB bottleneck measured in j03 is the 128-symbol
    channel's information ceiling at 32x compression. Projecting to a k-dim
    subspace that still reconstructs near-losslessly (PCA probe: k=256 ->
    23.68 dB VAE ceiling) moves the bottleneck from
    "128 symbols x 4096-dim / 32x" to "128 symbols x 256-dim / 2x", trading a
    small VAE-ceiling loss (-5 dB) for a large channel-encoding gain.

    The projection is a plain Linear (global, like PCA) rather than spatial
    pooling, because the probe showed spatial downsampling to 16x16 caps at
    19.6 dB while global PCA to 256 dims caps at 23.68 dB.
    """

    def __init__(self, in_channels=4, latent_spatial=32, proj_dim=256,
                 proj_spatial=16, channel_uses=128, jscc_type="swin",
                 pca_init=None, **jscc_kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.latent_spatial = latent_spatial
        self.latent_dim = in_channels * latent_spatial * latent_spatial  # 4096
        self.proj_dim = proj_dim
        self.proj_spatial = proj_spatial
        assert proj_dim % (proj_spatial * proj_spatial) == 0, \
            "proj_dim must equal proj_channels * proj_spatial^2"
        self.proj_channels = proj_dim // (proj_spatial * proj_spatial)

        # Learnable linear projection (global, PCA-like but end-to-end trained)
        self.proj_down = nn.Linear(self.latent_dim, proj_dim)
        self.proj_up = nn.Linear(proj_dim, self.latent_dim)

        # Optional PCA initialization: load top-k right singular vectors and
        # the latent mean so the projection starts at the PCA reconstruction
        # ceiling instead of random (random init stalled at jscc50=14.7 dB
        # with lat_cos 0.66 after 3k steps; PCA init gives lat_cos ~0.84).
        # ckpt holds P256 [k,4096] (rows = PCA dirs) and mean [4096].
        if pca_init is not None:
            ck = torch.load(pca_init, map_location='cpu', weights_only=False)
            P = ck['P256']                       # [k, 4096]
            mu = ck['mean']                       # [4096]
            assert P.shape == (proj_dim, self.latent_dim), \
                f"PCA basis {P.shape} != ({proj_dim}, {self.latent_dim})"
            with torch.no_grad():
                self.proj_down.weight.data = P.clone()              # [k,4096]
                self.proj_down.bias.data = -(P @ mu).clone()        # [k]
                self.proj_up.weight.data = P.t().clone()            # [4096,k]
                self.proj_up.bias.data = mu.clone()                  # [4096]
            print(f"  [pca_init] loaded {pca_init}: P {tuple(P.shape)}, "
                  f"energy {ck.get('energy', float('nan')):.3f}, mean {tuple(mu.shape)}")

        # SwinJSCC on the compact 2D grid [proj_channels, proj_spatial, proj_spatial]
        if jscc_type == "swin":
            self.jscc = SwinJSCC(
                in_channels=self.proj_channels,
                channel_uses=channel_uses,
                latent_spatial=proj_spatial,
                **{k: jscc_kwargs.get(k) for k in
                   ['embed_dim', 'depths', 'num_heads', 'window_size'] if k in jscc_kwargs}
            )
        else:
            raise ValueError("LowDimLatentJSCC currently supports jscc_type='swin' only")

    def forward(self, z, snr_db):
        """Encode/transmit/decode latent through low-dim projection + JSCC.

        Args:
            z:     [B, 4, 32, 32] clean latent
            snr_db: [B] or scalar channel SNR

        Returns:
            z_hat: [B, 4, 32, 32] channel-corrupted latent
        """
        B = z.shape[0]
        z_flat = z.reshape(B, self.latent_dim)             # [B, 4096]
        z_low = self.proj_down(z_flat)                      # [B, k]
        z_low_2d = z_low.reshape(B, self.proj_channels,
                                 self.proj_spatial, self.proj_spatial)
        z_hat_low_2d = self.jscc(z_low_2d, snr_db)         # [B, C_p, H_p, W_p]
        z_hat_low = z_hat_low_2d.reshape(B, self.proj_dim)
        z_hat_flat = self.proj_up(z_hat_low)               # [B, 4096]
        z_hat = z_hat_flat.reshape(B, self.in_channels,
                                   self.latent_spatial, self.latent_spatial)
        return z_hat


# ================================================================
#  Trainer
# ================================================================

class LDSCTrainerVAE:
    """Trainer for LDSC v2.2 — Two-Stage: JSCC Pretrain + Velocity Joint.

    v2.2 changes (based on round-3 experiment diagnosis):
      - Round-3 (v2.1 residual target) fixed JSCC training (PSNR_raw +1.7dB)
        but the DiT learned Δ≈0 (no denoising gain). Root cause: with a
        well-trained JSCC the residual z_0-z_hat carries mostly unlearnable
        noise, and the residual loss gradient is too weak for the DiT.
      - v2.2: keep v2.1 Stage-1 JSCC pretraining (works), but Stage-2 restores
        the VELOCITY target v = (z_0-z_hat)/(1-t) whose gradient is amplified
        by 1/(1-t) — giving the DiT a strong learning signal. Since JSCC is
        now well trained, the residual Δ is small, so the velocity loss stays
        bounded (unlike round-2 where a weak JSCC made it explode).

    Training flow (training ≡ inference, anchored):
      1. z_0 = VAE.encode(x)           → clean latent [4,32,32]
      2. z_hat = LatentJSCC(z_0, snr)  → corrupted latent
      3. t = t_match(snr) = √γ/(1+√γ)  → anchored flow time
      4. z_t = z_hat                   → anchor channel output (NO extra noise)
      5. v_pred = model(z_t, t, snr, z_hat) → velocity
      6. Stage1: L = MSE(z_0, z_hat)                        (JSCC only)
         Stage2: L = MSE(v_pred, (z_0-z_t)/(1-t)) + λ·MSE(z_0, z_hat)
      Inference: ẑ₀ = z_hat + (1-t)·v_pred
    """

    def __init__(self, config):
        self.config = config
        self.device = config["device"]

        # ---- VAE (frozen) ----
        vae_cfg = config.get("vae", {})
        self.vae = VAEWrapper(device=self.device, model_id=vae_cfg.get("model_id", "stabilityai/sd-vae-ft-mse"))
        self.latent_channels = self.vae.latent_channels  # 4
        self.latent_spatial = self.vae.latent_spatial    # 32
        self.latent_dim = self.vae.latent_dim             # 4096

        # ---- Latent JSCC (spatial preserving) ----
        jscc_type = config.get("jscc_type", "swin")
        channel_uses = config["channel_uses"]
        lowdim_cfg = config.get("lowdim", {})
        if lowdim_cfg.get("enabled", False):
            # Direction 1: project 4096-dim latent to k-dim before JSCC
            proj_dim = lowdim_cfg["proj_dim"]
            proj_spatial = lowdim_cfg.get("proj_spatial", 16)
            swin_cfg = lowdim_cfg.get("swin", {})
            pca_init = lowdim_cfg.get("pca_init")
            if pca_init and not os.path.isabs(pca_init):
                pca_init = os.path.join(os.getcwd(), pca_init)
            self.jscc = LowDimLatentJSCC(
                in_channels=self.latent_channels,
                latent_spatial=self.latent_spatial,
                proj_dim=proj_dim,
                proj_spatial=proj_spatial,
                channel_uses=channel_uses,
                jscc_type=jscc_type,
                pca_init=pca_init,
                embed_dim=swin_cfg.get("embed_dim", 96),
                depths=tuple(swin_cfg.get("depths", [2, 2])),
                num_heads=tuple(swin_cfg.get("num_heads", [4, 6])),
                window_size=swin_cfg.get("window_size", 4),
            ).to(self.device)
            print(f"  LowDimLatentJSCC: {jscc_type.upper()} -> {channel_uses} symbols, "
                  f"proj {self.latent_dim}->{proj_dim} ({proj_spatial}x{proj_spatial}x"
                  f"{self.jscc.proj_channels}), compression {proj_dim//channel_uses}x")
        else:
            self.jscc = SpatialLatentJSCC(
                in_channels=self.latent_channels,
                latent_spatial=self.latent_spatial,
                channel_uses=channel_uses,
                jscc_type=jscc_type,
                **jscc_kwargs_from_config(config),
            ).to(self.device)
            _n = sum(p.numel() for p in self.jscc.parameters())
            print(f"  SpatialLatentJSCC: {jscc_type.upper()} -> {channel_uses} symbols "
                  f"({_n/1e6:.2f}M params)")

        # ---- DiTModelLatent (latent-space diffusion) ----
        dit_config = config.get("dit", {})
        self.diffusion_model = DiTModelLatent(
            latent_size=self.latent_spatial,
            in_channels=self.latent_channels,
            patch_size=dit_config.get("patch_size", 2),
            hidden_size=dit_config.get("hidden_size", 512),
            depth=dit_config.get("depth", 14),
            num_heads=dit_config.get("num_heads", 8),
            mlp_ratio=dit_config.get("mlp_ratio", 4.0),
            snr_cond=True,
        ).to(self.device)

        total_params = sum(p.numel() for p in self.diffusion_model.parameters())
        print(f"  DiTModelLatent: {total_params:,} params")

        # ---- Flow Matching (standard, latent space) ----
        flow_config = config.get("flow", {})
        # Flow construction.
        #   "point" (default) -- train only at the anchor state, z_t = z_hat.
        #   "path"            -- train on the straight line from z_hat (at
        #                        t_anchor) to z_0 (at t=1), so the velocity
        #                        field is defined along a trajectory and the
        #                        multi-step loop in eval_vae becomes usable.
        self.flow_scheme = flow_config.get("scheme", "point")
        if self.flow_scheme not in ("point", "path"):
            raise ValueError("flow.scheme must be 'point' or 'path'")
        print("  [flow] scheme=%s" % self.flow_scheme)
        self.diffusion = FlowMatching(num_timesteps=flow_config.get("num_timesteps", 1000))
        # const_t_idx freezes the timestep embedding to one value: the DiT then
        # receives no flow-time information and must condition on snr_db alone.
        # Motivated by the probe (scripts/probe_t_conditioning.py): under the
        # effective-distortion anchor t spans only 0.289..0.370 over 30 dB, and
        # sweeping t_idx 0..999 moves PSNR by 0.114 dB / LPIPS by 0.0104 --
        # i.e. the conditioning is near-inert. The historical anchor spans
        # 0.360..0.947 and the same sweep moves LPIPS by 0.1428, 14x more, so
        # the inertness is a property of the effective anchor, not of the net.
        # Read by BOTH the training step and reconstruct_latent so they cannot
        # drift apart.
        self.const_t_idx = flow_config.get("const_t_idx", None)
        print("  Process: Latent Space Flow Matching (VAE)" + (
            "  [const_t_idx=%s -> time conditioning disabled]" % self.const_t_idx
            if self.const_t_idx is not None else ""))

        # ---- JSCC reconstruction loss weight (v2.1: 0.1 → 0.5) ----
        self.jscc_loss_weight = config["training"].get("jscc_loss_weight", 0.5)  # λ_jscc

        # ---- JSCC loss domain: 'latent' (MSE(z0,zhat)) or 'pixel' ----
        # 'pixel' propagates the JSCC loss through the frozen VAE decoder to
        # align channel training with final pixel fidelity (DiffJSCC-style).
        self.jscc_loss_domain = config["training"].get("jscc_loss_domain", "latent")
        if self.jscc_loss_domain not in ("latent", "pixel"):
            raise ValueError("jscc_loss_domain must be 'latent' or 'pixel'")

        # ---- Sever the flow branch from the JSCC (see the loss for why) ----
        # Default False so every pre-existing run stays exactly reproducible;
        # a run with this on is only comparable to another with it on.
        self.detach_zhat = bool(config["training"].get("detach_zhat", False))

        # ---- Two-stage training (v2.1) ----
        self.stage1_steps = config["training"].get("stage1_steps", 0)  # 0 = disabled
        self.stage1_lr = config["training"].get("stage1_lr", 1e-3)
        self.joint_lr = config["training"]["lr"]

        # ---- Stage-2 mode (v2.3) ----
        #   'joint'         unfreeze the DiT, train JSCC + DiT together (historical)
        #   'freeze_jscc'   keep the DiT trainable but FREEZE the JSCC codec, so
        #                   the whole of the stage-2 gradient goes to the
        #                   generative receiver.
        # Why freeze_jscc exists: in the joint runs the JSCC term was measured at
        # 1.4% of the total gradient (flow=8.46 vs lambda*jscc=0.12), i.e. the
        # codec was effectively frozen by accident while the DiT got everything.
        # Giving the codec a dedicated phase and then freezing it deliberately
        # makes that explicit and lets the two be evaluated separately.
        self.stage2_mode = config["training"].get("stage2_mode", "joint")
        if self.stage2_mode not in ("joint", "freeze_jscc"):
            raise ValueError("stage2_mode must be 'joint' or 'freeze_jscc'")
        self._jscc_frozen = False

        # Train the DiT against a FIXED codec from step 0. Used by the
        # rectified-flow experiment: the question is whether the refiner can
        # learn an integrable velocity field, and that question is confounded
        # if the encoder is moving underneath it at the same time.
        if config["training"].get("freeze_jscc_from_start", False):
            for p in self.jscc.parameters():
                p.requires_grad = False
            self._jscc_frozen = True
            print("[freeze] JSCC frozen from step 0; only the DiT trains")

        # ---- Anchor calibration (v2.3) ----
        #   'channel'   (historical): t = f(channel SNR) only, i.e. the received
        #               latent is assumed to differ from the clean one by channel
        #               noise alone.
        #   'effective'            : t = f(total distortion), counting the JSCC's
        #               own reconstruction error as well.
        # Measured (scripts/measure_compression_vs_noise.py, j03 checkpoint,
        # 256 test images): compression distortion is 28x the channel noise at
        # 10 dB and 762x at 25 dB, so on this transmitter the channel SNR alone
        # is a poor index of corruption and the anchor lands at 0.760 where it
        # should be 0.369.
        anchor_cfg = config.get("anchor", {}) or {}
        self.anchor_mode = anchor_cfg.get("mode", "channel")
        if self.anchor_mode not in ("channel", "effective"):
            raise ValueError("anchor.mode must be 'channel' or 'effective'")
        self.anchor_sigma_c2 = float(anchor_cfg.get("sigma_c2", 0.0))
        self.anchor_signal_power = float(anchor_cfg.get("signal_power", 1.0))
        if self.anchor_mode == "channel":
            # forces exact historical behaviour regardless of the other fields
            self.anchor_sigma_c2 = 0.0
            self.anchor_signal_power = 1.0
            print("  [anchor] mode=channel  t = f(channel SNR) only  (historical)")
        else:
            print("  [anchor] mode=effective  t = f(total distortion)  "
                  "sigma_c2=%.4f signal_power=%.4f" % (self.anchor_sigma_c2,
                                                       self.anchor_signal_power))

        # ---- Optimizer ----
        base_params = (
            list(self.jscc.parameters())
            + list(self.diffusion_model.parameters())
        )
        # Optional: unfreeze the VAE encoder. The default pipeline freezes it,
        # which is the premise of the paper; this flag exists for the
        # experiment that asks whether an encoder told about the 128-symbol
        # budget would produce a more compressible latent. A 10x lower LR
        # because the encoder sits directly under a frozen decoder and drifts
        # out of its manifold easily.
        self.unfreeze_encoder = bool(
            config["training"].get("unfreeze_encoder", False))
        enc_params = []
        if self.unfreeze_encoder:
            for p in list(self.vae.vae.encoder.parameters()) +                     list(self.vae.vae.quant_conv.parameters()):
                p.requires_grad = True
                enc_params.append(p)
            print("[encoder] UNFROZEN: %.2f M parameters at 0.1x LR"
                  % (sum(p.numel() for p in enc_params) / 1e6))
        trainable_params = base_params + enc_params
        groups = [{"params": base_params, "lr": self.joint_lr}]
        if enc_params:
            groups.append({"params": enc_params, "lr": self.joint_lr * 0.1})
        self.optimizer = torch.optim.AdamW(
            groups,
            lr=self.joint_lr,
            weight_decay=config["training"]["weight_decay"],
        )
        self.ema_params = [p.clone().detach() for p in trainable_params]
        self.ema_rate = config["training"]["ema_rate"]
        self._n_jscc_params = len(list(self.jscc.parameters()))  # for EMA slicing

        # Stage 1: freeze DiT, train JSCC alone with higher LR
        if self.stage1_steps > 0:
            for p in self.diffusion_model.parameters():
                p.requires_grad = False
            self.optimizer.param_groups[0]["lr"] = self.stage1_lr
            print(f"[stage1] DiT frozen, JSCC pretraining for {self.stage1_steps} steps "
                  f"(lr={self.stage1_lr})")
        print(f"Trainable params: {sum(p.numel() for p in trainable_params):,}")

        # ---- SNR schedule ----
        self.snr_min = config["channel"]["snr_min"]
        self.snr_max = config["channel"]["snr_max"]
        # E3 ablation: t sampling strategy (anchored = SNR-determined; uniform = SNR-independent)
        self.t_sampling = config["training"].get("t_sampling", "anchored")

        self.step = 0

    def _switch_to_joint(self):
        """Switch from Stage 1 (JSCC-only) to Stage 2.

        Behaviour is chosen by training.stage2_mode:
          'joint'       -- unfreeze the DiT and train JSCC + DiT together.
          'freeze_jscc' -- unfreeze the DiT but freeze the JSCC codec, so the
                           codec keeps the representation Stage 1 taught it and
                           the DiT specialises on channel denoising alone.
        The frozen side is excluded from the update automatically: AdamW skips
        parameters whose .grad is None, and requires_grad=False yields exactly
        that, so no optimizer surgery is needed.
        """
        for p in self.diffusion_model.parameters():
            p.requires_grad = True
        if self.stage2_mode == "freeze_jscc":
            for p in self.jscc.parameters():
                p.requires_grad = False
            self._jscc_frozen = True
            print(f"[stage2] JSCC FROZEN at step {self.step}; DiT-only training "
                  f"(lr={self.joint_lr}). The JSCC term no longer reaches any "
                  f"trainable parameter, so it is dropped from the objective.",
                  flush=True)
        else:
            self._jscc_frozen = False
            print(f"[stage2] Joint training starts at step {self.step} "
                  f"(lr={self.joint_lr}, λ_jscc={self.jscc_loss_weight})",
                  flush=True)
        self.optimizer.param_groups[0]["lr"] = self.joint_lr

    def train_step(self, x):
        """Single training step.

        1. Encode image to latent (VAE, frozen)
        2. JSCC transmit (corrupted latent)
        3. Flow matching denoising
        4. Joint loss: flow_loss + λ·jscc_loss

        Args:
            x: [B, 3, 256, 256] clean images

        Returns:
            dict with metrics
        """
        B = x.shape[0]
        device = x.device

        # Per-sample random SNR
        snr_db = torch.empty(B, device=device).uniform_(self.snr_min, self.snr_max)

        # Step 1: Encode to latent space (frozen VAE)
        with torch.no_grad():
            z_0 = (self.vae.encode_with_grad(x) if self.unfreeze_encoder
                   else self.vae.encode(x))  # [B, 4, 32, 32]

        # Step 2: JSCC encode → channel → decode
        z_hat = self.jscc(z_0, snr_db)  # [B, 4, 32, 32] corrupted latent

        # Step 3: DSC v2.2 — anchored flow matching with velocity target
        # Theorem (v2.0, unchanged): AWGN channel p(z_hat|z_0)=N(z_0,(1/γ)I) is
        # statistically isomorphic to the OT-CFM scaled flow state when
        #   t = t_match = √γ/(1+√γ),  γ = 10^(SNR_dB/10)
        # Anchor the channel output DIRECTLY as z_t (NO extra Gaussian noise).
        # v2.2: Stage-2 uses the VELOCITY target v = (z_0-z_hat)/(1-t) whose
        # 1/(1-t) amplification gives the DiT a strong learning signal
        # (round-3 residual target left the DiT at Δ≈0).
        if isinstance(snr_db, (int, float)):
            snr_db_th = torch.full((B,), snr_db, device=device)
        elif snr_db.dim() == 0:
            snr_db_th = snr_db.unsqueeze(0).expand(B)
        else:
            snr_db_th = snr_db

        t_anchor = snr_to_anchor_time(snr_db_th, self.anchor_sigma_c2,
                                      self.anchor_signal_power)
        if not torch.is_tensor(t_anchor):
            t_anchor = torch.full((B,), float(t_anchor), device=device)
        else:
            t_anchor = t_anchor.reshape(-1).expand(B)

        if self.t_sampling == "uniform":
            # E3 ablation control: t independent of SNR (z_t = z_hat unchanged,
            # isolates the t-conditioning variable only)
            t = torch.empty(B, device=device).uniform_(0.05, 0.95)
        else:
            # anchor: deterministic in SNR, either channel-only (historical) or
            # indexed by total distortion (see anchor_mode in __init__)
            t = t_anchor.clone()
        t_idx = (torch.full_like(t, int(self.const_t_idx), dtype=torch.long)
                 if self.const_t_idx is not None
                 else self.diffusion._t_to_index(t))

        # Stage 1 (JSCC-only pretrain): skip DiT forward entirely
        if self.stage1_steps > 0 and self.step == self.stage1_steps:
            self._switch_to_joint()
        in_stage1 = self.stage1_steps > 0 and self.step < self.stage1_steps

        if in_stage1:
            flow_loss = torch.tensor(0.0, device=device)
        else:
            # Anchor: z_t = z_hat (no blending with noise)
            #
            # detach_zhat severs the flow branch from the JSCC. Without it,
            # z_hat reaches the JSCC through THREE paths: as the integrated
            # state z_t, as the conditioning z_cond, and -- the degenerate one
            # -- through the loss TARGET (z_0 - z_t)/(1-t), which contains the
            # model's own output. The JSCC therefore receives two conflicting
            # objectives at once: its own MSE wants z_hat -> z_0, while the
            # flow target wants z_hat -> z_0 - (1-t)*v_pred. The conflict is
            # scaled by 1/(1-t): 3.9x at the historical anchor (t=0.745) and
            # 1.5x at the effective-distortion anchor (t=0.342). That scaling
            # is why correcting the anchor moved psnr_raw by 0.93 dB -- a
            # change to the flow's starting time, showing up in the JSCC's own
            # output. Detaching removes the conflict while leaving the 1/(1-t)
            # amplification that the docstring above says the DiT needs.
            z_src = z_hat.detach() if self.detach_zhat else z_hat

            if self.flow_scheme == "path":
                # Rectified-flow construction. z_src is the state at
                # t = t_anchor; z_0 is the state at t = 1. Sample a point on
                # the straight line between them instead of always training at
                # the anchor. The TARGET is unchanged -- it is the constant
                # velocity of that line, (z_0 - z_src)/(1 - t_anchor) -- so at
                # t = t_anchor this reduces exactly to the point scheme. What
                # changes is that the network now sees states along the path,
                # which is what makes the field integrable: eval_vae's
                # multi-step loop (z <- z + dt*v, conditioning fixed at z_hat)
                # then steps through states it was trained on.
                # Conditioning is held at the anchor state, matching that loop.
                ta = t_anchor.view(-1, 1, 1, 1)
                u = ta + (1.0 - ta) * torch.rand_like(ta)      # t ~ U[t_a, 1]
                z_t = z_src + ((u - ta) / (1.0 - ta)) * (z_0 - z_src)
                target = (z_0 - z_src) / (1.0 - ta)
                tt = u.view(-1)
                t_idx = (torch.full_like(tt, int(self.const_t_idx), dtype=torch.long)
                         if self.const_t_idx is not None
                         else self.diffusion._t_to_index(tt))
                # No z_cond here, and that is the point. Conditioning on the
                # anchor state would let the network solve the interpolant
                # algebraically -- z_0 = z_src + (z_t - z_src)/alpha -- since
                # alpha is a function of t, which it is given. The flow loss
                # then falls to ~0.01 within a thousand steps without any
                # field being learned (measured: 0.29 -> 0.01 in 1200 steps
                # with z_cond=z_src). Conditioning on (t, SNR) only forces the
                # state to carry the information, which is the standard
                # rectified-flow setting and the one channel-aware receivers
                # use. At t = t_anchor, z_t IS the received latent, so the
                # receiver still starts from what the channel delivered.
                v_pred = self.diffusion_model(z_t, t_idx, snr_db=snr_db,
                                              z_cond=None)
            else:
                z_t = z_src
                v_pred = self.diffusion_model(z_t, t_idx, snr_db=snr_db, z_cond=z_t)

                # Velocity target: v_true = (z_0 - z_t)/(1-t); integrate t_match → 1
                t_reshape = t.view(-1, 1, 1, 1)  # [B, 1, 1, 1] for broadcasting
                target = (z_0 - z_t) / (1.0 - t_reshape)
            flow_loss = F.mse_loss(v_pred, target)

        # Step 4: JSCC reconstruction loss (latent or pixel domain)
        if self.jscc_loss_domain == "pixel":
            # Pixel-fidelity JSCC loss: differentiable through the frozen VAE
            # decoder (decode_with_grad keeps z_hat's autograd, VAE params stay
            # frozen). Aligns the channel encoding with final pixel error
            # instead of latent MSE — the DiffJSCC insight (end-to-end pixel
            # objective) applied inside LDSC's latent framework.
            jscc_loss = F.mse_loss(x, self.vae.decode_with_grad(z_hat))
        else:
            jscc_loss = F.mse_loss(z_0, z_hat)

        # Step 5: Total loss.
        # With a frozen codec (stage2_mode='freeze_jscc') the JSCC term cannot
        # reach any trainable parameter, so adding it would only rescale the
        # objective by an irrelevant constant. The value is still reported --
        # it is the frozen codec's reconstruction error, a useful readout --
        # but it is excluded from what is optimised.
        if self._jscc_frozen:
            total_loss = flow_loss
        else:
            total_loss = flow_loss + self.jscc_loss_weight * jscc_loss

        # Optimize
        self.optimizer.zero_grad()
        if os.environ.get("LDSC_GRAD_PROBE"):
            # Diagnostic: how much of the JSCC's gradient arrives from the flow
            # branch rather than from its own MSE term. With detach_zhat this
            # must be exactly zero; without it, this is the parasitic path.
            # Must run BEFORE backward() -- that call frees the graph.
            _gp = list(self.jscc.parameters())
            _g = torch.autograd.grad(flow_loss, _gp, retain_graph=True,
                                     allow_unused=True)
            _nf = sum(float(t.pow(2).sum()) for t in _g if t is not None) ** 0.5
            _gj = torch.autograd.grad(self.jscc_loss_weight * jscc_loss, _gp,
                                      retain_graph=True, allow_unused=True)
            _nj = sum(float(t.pow(2).sum()) for t in _gj if t is not None) ** 0.5
            print("[gradprobe] detach=%s  ||g_flow||=%.4e  ||g_jscc||=%.4e  "
                  "ratio=%.2f" % (self.detach_zhat, _nf, _nj,
                                  _nf / max(_nj, 1e-30)), flush=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.jscc.parameters()) + list(self.diffusion_model.parameters()), 1.0
        )
        self.optimizer.step()

        # EMA
        ema_params_list = (
            list(self.jscc.parameters())
            + list(self.diffusion_model.parameters())
            + (list(self.vae.vae.encoder.parameters())
               + list(self.vae.vae.quant_conv.parameters())
               if self.unfreeze_encoder else [])
        )
        update_ema(self.ema_params, ema_params_list, rate=self.ema_rate)

        self.step += 1

        # Latent-space similarity between clean and received latents
        # (monitoring metric only -- not used by any loss term)
        with torch.no_grad():
            z_sim = F.cosine_similarity(z_hat.reshape(B, -1), z_0.reshape(B, -1), dim=-1)

        return {
            "loss": total_loss.item(),
            "flow_loss": flow_loss.item(),
            "jscc_loss": jscc_loss.item(),
            "z_sim": z_sim.mean().item(),
            "snr": snr_db.mean().item(),
            "t_anchor": t.float().mean().item(),
        }

    @torch.no_grad()
    def reconstruct_latent(self, z_hat, snr_db):
        """DSC v2.2 single-step latent reconstruction (anchored velocity).

        Channel-Flow Isomorphism (v2.0, unchanged): z_hat IS the flow state
        at t = t_match. Anchor directly (no extra noise), then integrate the
        ODE forward from t_match to t=1 (clean endpoint) with one Euler step:
          z_t    = z_hat
          t      = √γ/(1+√γ)
          ẑ₀     = z_t + (1-t)·v_θ(z_t, t, snr, z_cond=z_hat)

        High SNR (t→1): tiny step, z_recon ≈ z_hat (channel already clean).
        Low SNR  (t→0): full denoising toward the latent prior.

        Args:
            z_hat:  [B, 4, 32, 32] received (corrupted) latent
            snr_db: scalar channel SNR

        Returns:
            z_recon: [B, 4, 32, 32] denoised latent
        """
        B, device = z_hat.shape[0], z_hat.device
        t_anchor = snr_to_anchor_time(snr_db)

        # Anchor: z_t = z_hat — predict velocity at the anchored point
        t_idx = (torch.full((B,), int(self.const_t_idx), device=device,
                            dtype=torch.long)
                 if self.const_t_idx is not None
                 else self.diffusion._t_to_index(
                     torch.full((B,), t_anchor, device=device)))
        v_pred = self.diffusion_model(z_hat, t_idx, snr_db=snr_db, z_cond=z_hat)

        # Single-step Euler (forward to t=1): z_recon = z_t + (1-t)·v_pred
        z_recon = z_hat + (1.0 - t_anchor) * v_pred
        return z_recon

    @torch.no_grad()
    def reconstruct_latent_with_ema(self, z_hat, snr_db):
        """Reconstruct latent using EMA weights (diffusion model only)."""
        # Save current params
        model_params = list(self.diffusion_model.parameters())
        saved = [p.data.clone() for p in model_params]

        # Load EMA — skip JSCC params at the start of ema_params
        ema_start = self._n_jscc_params
        ema_end = ema_start + len(model_params)
        with torch.no_grad():
            for p, ema_p in zip(model_params, self.ema_params[ema_start:ema_end]):
                p.data.copy_(ema_p)

        z_recon = self.reconstruct_latent(z_hat, snr_db)

        # Restore original params
        with torch.no_grad():
            for p, saved_p in zip(model_params, saved):
                p.data.copy_(saved_p)

        return z_recon

    @torch.no_grad()
    def sample(self, x, snr_db=10.0):
        """Generate reconstructions for visualization.

        Args:
            x: [B, 3, 256, 256] images
            snr_db: fixed SNR for sampling

        Returns:
            x_recon: [B, 3, 256, 256] reconstructed images
            z_metrics: dict with latent similarity metrics
        """
        B = x.shape[0]
        z_0 = self.vae.encode(x)

        # JSCC transmit
        z_hat = self.jscc(z_0, snr_db)

        # VAE single-step reconstruction
        z_recon = self.reconstruct_latent(z_hat, snr_db)
        z_recon_ema = self.reconstruct_latent_with_ema(z_hat, snr_db)

        # Decode all to pixel space
        x_hat_jscc = self.vae.decode(z_hat)        # raw JSCC (no denoising)
        x_hat_recon = self.vae.decode(z_recon)      # single-step
        x_hat_ema = self.vae.decode(z_recon_ema)     # with EMA

        # Metrics (pixel space)
        eps = 1e-8
        jscc_psnr = 20 * torch.log10(2.0 / torch.sqrt(F.mse_loss(x_hat_jscc, x[:B]).clamp(min=eps)))
        recon_psnr = 20 * torch.log10(2.0 / torch.sqrt(F.mse_loss(x_hat_recon, x[:B]).clamp(min=eps)))
        ema_psnr = 20 * torch.log10(2.0 / torch.sqrt(F.mse_loss(x_hat_ema, x[:B]).clamp(min=eps)))

        # Latent similarity metrics
        z_sim_before = F.cosine_similarity(z_hat.reshape(B, -1), z_0.reshape(B, -1), dim=-1)
        z_sim_after = F.cosine_similarity(z_recon.reshape(B, -1), z_0.reshape(B, -1), dim=-1)

        print(f"  [sample] SNR={snr_db:.0f}dB | "
              f"P_jsc={jscc_psnr:.1f} | P_rec={recon_psnr:.1f} | P_ema={ema_psnr:.1f} | "
              f"z_sim: {z_sim_before.mean():.4f} → {z_sim_after.mean():.4f}")

        return x_hat_ema, {
            "psnr_jscc": jscc_psnr.item(),
            "psnr_recon": recon_psnr.item(),
            "psnr_ema": ema_psnr.item(),
            "z_sim_before": z_sim_before.mean().item(),
            "z_sim_after": z_sim_after.mean().item(),
        }

    def save_checkpoint(self, path, step):
        """Save VAE model checkpoint."""
        blob = {
            "step": step,
            "jscc": self.jscc.state_dict(),
            "diffusion_model": self.diffusion_model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ema_params": self.ema_params,
        }
        # When the encoder is trainable its weights were previously recoverable
        # only from ema_params by position, which is fragile (the JSCC ties 12
        # weight pairs, so parameters() and state_dict() disagree on length).
        # Save them by name.
        if getattr(self, "unfreeze_encoder", False):
            blob["vae_encoder"] = self.vae.vae.encoder.state_dict()
            blob["vae_quant_conv"] = self.vae.vae.quant_conv.state_dict()
        torch.save(blob, os.path.join(path, f"model_vae_{step:06d}.pt"))
        print(f"Saved checkpoint to {path}/model_vae_{step:06d}.pt")

    def load_checkpoint(self, checkpoint_path, strict=True):
        """Load VAE model checkpoint."""
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.jscc.load_state_dict(ckpt["jscc"])
        if strict:
            self.diffusion_model.load_state_dict(ckpt["diffusion_model"])
        else:
            missing, unexpected = self.diffusion_model.load_state_dict(
                ckpt["diffusion_model"], strict=False)
            if missing:
                print(f"  Missing keys (random init): {missing[:5]}...")
            if unexpected:
                print(f"  Unexpected keys: {unexpected[:5]}...")
        if "optimizer" in ckpt and strict:
            # A resume that changes the parameter set (e.g. unfreezing the VAE
            # encoder adds a second param group) cannot restore optimizer
            # state. Fall back to a fresh optimizer; the objective changed
            # anyway, so the momentum would be stale.
            try:
                self.optimizer.load_state_dict(ckpt["optimizer"])
            except ValueError as e:
                print("  [resume] optimizer state skipped: %s" % e)
                self.ema_params = [p.clone().detach()
                                   for g in self.optimizer.param_groups
                                   for p in g["params"]]
                self.step = ckpt["step"]
                return
            self.ema_params = ckpt["ema_params"]
            self.step = ckpt["step"]
        print(f"Loaded checkpoint from {checkpoint_path} (step {self.step})")


# ================================================================
#  Data
# ================================================================

class _ListImageDataset(torch.utils.data.Dataset):
    """Images named by an explicit list file.

    Exists so a training run can be pinned to a split that is disjoint from the
    evaluation set. Loading a directory instead (`ImageFolder`) is what made
    every pre-2026-10 checkpoint train on its own test images: the eval scripts
    take `Subset(ds, range(N))` from the SAME folder the trainer read in full.
    """

    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        return self.transform(img), 0


def get_celeba_dataloader(data_dir, image_size, batch_size, num_workers=0,
                          file_list=None):
    """Load CelebA-HQ dataset (256×256).

    file_list: optional path to a newline-separated image list. When given, the
    run trains ONLY on those images — this is how the leak-free split
    (data/splits/celeba_hq_256/train) is enforced. When omitted, the whole
    directory is used, matching the historical behaviour.
    """
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
    ])
    if file_list:
        with open(file_list, encoding='utf-8') as f:
            paths = [ln.strip() for ln in f if ln.strip()]
        missing = [p for p in paths[:1000] if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(
                '%d of the first 1000 listed images are missing, e.g. %s'
                % (len(missing), missing[0]))
        dataset = _ListImageDataset(paths, transform)
        print(f"Dataset size: {len(dataset)} (list {os.path.basename(file_list)})")
    else:
        dataset = datasets.ImageFolder(root=data_dir, transform=transform)
        print(f"Dataset size: {len(dataset)} (whole directory)")
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True, pin_memory=True
    )
    print(f"Batches: {len(dataloader)}")
    return dataloader


# ================================================================
#  Main
# ================================================================

def main():
    parser = argparse.ArgumentParser(description="Train LDSC v3 — VAE Latent Flow Matching")
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parser.add_argument("--config", type=str,
                        default=os.path.join(project_root, "configs/vae_default.yaml"))
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Path to CelebA-HQ dataset")
    parser.add_argument("--file_list", type=str, default=None,
                        help="Optional newline-separated image list; restricts "
                             "training to those images (leak-free split).")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--reset-step", action="store_true",
                        help="after --resume, restart the step counter at 0; use "
                             "when the resumed run changes the objective")
    parser.add_argument("--t_sampling", type=str, default=None,
                        help="anchored (default) | uniform (E3 ablation control)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seeds torch/numpy/random. Unset by default, which "
                             "is how every pre-existing run was made: they "
                             "differed silently from each other by more than "
                             "the effects being compared. Setting it makes a "
                             "run reproducible and a pair of runs paired.")
    parser.add_argument("--detach_zhat", action="store_true",
                        help="Sever the flow branch from the JSCC (cuts the "
                             "gradient path through z_t, z_cond and the loss "
                             "target). Without it the JSCC is trained mostly by "
                             "the flow loss, whose target contains the JSCC's "
                             "own output.")
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints_vae",
                        help="checkpoint subdirectory under project root (ablation isolation)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    config["device"] = f"cuda:{args.gpu}"
    config["checkpoint_dir"] = os.path.join(project_root, args.ckpt_dir)
    os.makedirs(config["checkpoint_dir"], exist_ok=True)
    if args.t_sampling is not None:
        config.setdefault("training", {})["t_sampling"] = args.t_sampling
    if args.seed is not None:
        import random as _random
        _random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print("[seed] %d" % args.seed, flush=True)
    if args.detach_zhat:
        config.setdefault("training", {})["detach_zhat"] = True

    # ---- Data ----
    dataloader = get_celeba_dataloader(
        args.data_dir,
        image_size=config["image_size"],
        batch_size=config["training"]["batch_size"],
        file_list=args.file_list,
    )

    # ---- Trainer ----
    trainer = LDSCTrainerVAE(config)
    if args.resume:
        trainer.load_checkpoint(args.resume)
        # A resumed run normally continues its step counter. That is wrong when
        # the resume is a CHANGE OF OBJECTIVE (the rectified-flow experiment):
        # the 50k steps already spent were spent on a different loss, so the new
        # budget has to start from zero or the loop exits before it starts.
        if args.reset_step:
            trainer.step = 0
            print("[resume] step counter reset to 0 (objective changed)")

    # ---- Training loop ----
    total_steps = config["training"]["total_steps"]
    log_interval = config["training"]["log_interval"]
    save_interval = config["training"]["save_interval"]
    sample_interval = config["training"].get("sample_interval", 2000)

    print(f"\nStarting VAE LATENT training for {total_steps} steps...")
    print(f"  Latent space: [{trainer.latent_channels}×{trainer.latent_spatial}×{trainer.latent_spatial}]")
    print(f"  JSCC: {config.get('jscc_type', 'cnn')} ({config['channel_uses']} symbols)")
    if trainer.stage1_steps > 0:
        print(f"  [v2.1] Two-stage: Stage1 JSCC-only {trainer.stage1_steps} steps "
              f"(lr={trainer.stage1_lr}) → Stage2 joint (λ_jscc={trainer.jscc_loss_weight})")
    else:
        print(f"  [v2.1] Joint training only (λ_jscc={trainer.jscc_loss_weight})")
    start_time = time.time()

    data_iter = iter(dataloader)

    try:
        while trainer.step < total_steps:
            try:
                x, _ = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                x, _ = next(data_iter)

            x = x.to(trainer.device)
            metrics = trainer.train_step(x)

            if trainer.step % log_interval == 0:
                elapsed = time.time() - start_time
                print(f"[{trainer.step:06d}/{total_steps}] "
                      f"loss={metrics['loss']:.4f} "
                      f"flow={metrics['flow_loss']:.4f} "
                      f"jscc={metrics['jscc_loss']:.4f} "
                      f"z_sim={metrics['z_sim']:.3f} "
                      f"snr={metrics['snr']:.1f}dB "
                      f"t_a={metrics['t_anchor']:.3f} "
                      f"time={elapsed:.0f}s")

            if trainer.step % save_interval == 0:
                trainer.save_checkpoint(config["checkpoint_dir"], trainer.step)

            if trainer.step % sample_interval == 0:
                x_recon, z_metrics = trainer.sample(x[:4])
                save_image(
                    torch.cat([x[:4], x_recon], dim=0),
                    os.path.join(config["checkpoint_dir"], f"sample_{trainer.step:06d}.png"),
                    nrow=4, normalize=True, value_range=(-1, 1)
                )

    except KeyboardInterrupt:
        print(f"\n[Interrupted at step {trainer.step}] Saving checkpoint...")
        trainer.save_checkpoint(config["checkpoint_dir"], trainer.step)
        print(f"Resume with: --resume {config['checkpoint_dir']}/model_vae_{trainer.step:06d}.pt")
        return

    print(f"Training complete! Total time: {time.time() - start_time:.0f}s")


if __name__ == "__main__":
    main()

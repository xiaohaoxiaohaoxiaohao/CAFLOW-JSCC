"""
Latent-Space Diffusion Transformer (DiTModelLatent) for LDSC v3.

Simplified DiT for VAE latent space:
  - Input:  z_t [B, 4, 32, 32]  (noisy VAE latent)
  - Condition: time + SNR embedding (NO semantic token)
  - Output: v_z [B, 4, 32, 32]  (latent velocity prediction)

Architecture differences from DiTModelJoint (CLIP-based):
  1. No semantic projection (sem_state_proj, sem_pos_embed)
  2. No semantic head (v_s prediction)
  3. Input channels: 4 (not 3)
  4. Patch size: 2 (for 32×32 latent → 16×16=256 tokens)
  5. Simpler: single output head (unpatchify → v_z)

Variant: can use with or without SNR conditioning.

Inherits core blocks (PatchEmbed, DiTBlock, FinalLayer) from diffusion_dit.py.

Usage:
    model = DiTModelLatent(image_size=32, in_channels=4, patch_size=2, ...)
    v_z = model(z_t, timesteps, snr_db=snr_db)
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import math
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from diffusion_dit import PatchEmbed, PositionEmbedding, DiTBlock, FinalLayer
from nn_utils import timestep_embedding


class DiTModelLatent(nn.Module):
    """Latent-Space Diffusion Transformer.

    Processes z_t (noisy VAE latent) through a transformer with
    adaLN-Zero conditioning (time + SNR).

    Args:
        latent_size: spatial size of latent (default 32 for 256×256 images)
        in_channels: latent channels (4 for SD VAE)
        patch_size: latent patch size (default 2 → 16×16=256 tokens)
        hidden_size: transformer dimension (default 512)
        depth: number of DiT blocks (default 14)
        num_heads: attention heads (default 8)
        mlp_ratio: MLP dim ratio (default 4.0)
        snr_cond: enable SNR condition embedding
    """

    def __init__(
        self,
        latent_size=32,       # spatial: H_lat = H_img / 8
        in_channels=4,        # SD VAE latent channels
        patch_size=2,         # latent patch size
        hidden_size=512,
        depth=14,
        num_heads=8,
        mlp_ratio=4.0,
        snr_cond=True,
    ):
        super().__init__()

        self.latent_size = latent_size
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.depth = depth
        self.snr_cond = snr_cond
        self.latent_dim = in_channels * latent_size * latent_size  # 4096

        num_patches = (latent_size // patch_size) ** 2  # 256 for 32/2

        # --- Patch Embed (latent → tokens) ---
        self.patch_embed = PatchEmbed(patch_size, in_channels, hidden_size)

        # --- Position Embed (learned) ---
        self.pos_embed = PositionEmbedding(num_patches, hidden_size)

        # --- Time Embedding ---
        time_embed_dim_raw = hidden_size // 4
        time_embed_dim_proj = hidden_size
        self.time_embed = nn.Sequential(
            nn.Linear(time_embed_dim_raw, time_embed_dim_proj),
            nn.SiLU(),
            nn.Linear(time_embed_dim_proj, time_embed_dim_proj),
        )

        # --- SNR Embedding (optional) ---
        if snr_cond:
            self.snr_embed = nn.Sequential(
                nn.Linear(time_embed_dim_raw, time_embed_dim_proj),
                nn.SiLU(),
                nn.Linear(time_embed_dim_proj, time_embed_dim_proj),
            )
        else:
            self.snr_embed = None

        # --- Received Latent Conditioning (z_hat → spatial tokens) ---
        # Instead of element-wise add (which the model can easily ignore),
        # we concatenate z_cond tokens to the patch tokens along the feature
        # dimension, then project back to hidden_size. This forces the model
        # to explicitly process the channel corruption information.
        self.cond_patch_embed = PatchEmbed(patch_size, in_channels, hidden_size)
        self.cond_proj = nn.Linear(hidden_size * 2, hidden_size)  # concat → project

        # --- DiT Blocks ---
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, hidden_size, mlp_ratio)
            for _ in range(depth)
        ])

        # --- Output Head (unpatchify → v_z) ---
        self.final_layer = FinalLayer(hidden_size, patch_size, in_channels)

        # --- Initialize weights ---
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize weights following DiT principles."""
        nn.init.normal_(self.patch_embed.proj.weight, std=0.02)
        if self.patch_embed.proj.bias is not None:
            nn.init.constant_(self.patch_embed.proj.bias, 0)
        nn.init.normal_(self.pos_embed.pos_embed, std=0.02)
        # Initialize cond_proj to near-identity (concatenated halves → sum)
        nn.init.eye_(self.cond_proj.weight[:, :self.hidden_size])
        nn.init.eye_(self.cond_proj.weight[:, self.hidden_size:])
        nn.init.zeros_(self.cond_proj.bias)

    def forward(self, x, timesteps, snr_db=None, z_cond=None, **kwargs):
        """Forward pass — latent velocity prediction.

        Args:
            x:         [B, 4, H, W] noisy latent (H=W=latent_size)
            timesteps: [B] diffusion timestep (int in [0, num_timesteps-1])
            snr_db:    scalar or [B] channel SNR in dB
            z_cond:    [B, 4, H, W] optional received (JSCC-corrupted) latent
                       as conditioning signal. Pooled and projected to
                       conditioning embedding.

        Returns:
            v_z: [B, 4, H, W] predicted latent velocity
        """
        B, C, H, W = x.shape
        device = x.device

        # ---- 1. Conditioning: time + SNR ----
        t_embed = timestep_embedding(timesteps, self.hidden_size // 4)
        t_embed = self.time_embed(t_embed)  # [B, hidden_size]

        if snr_db is not None and self.snr_embed is not None:
            if not isinstance(snr_db, th.Tensor):
                snr_db = th.full((B,), snr_db, device=device, dtype=th.float)
            elif snr_db.dim() == 0:
                snr_db = snr_db.unsqueeze(0).expand(B)
            s_embed = self.snr_embed(
                timestep_embedding(snr_db, self.hidden_size // 4)
            )
            t_embed = t_embed + s_embed

        # NOTE: z_cond is NOT added to the conditioning embedding here.
        # Instead, it is patchified and added to the token sequence below,
        # preserving spatial information about channel corruption.

        c = t_embed  # [B, hidden_size]

        # ---- 2. Patchify latent → patch tokens ----
        x = self.patch_embed(x)    # [B, N, D]  (N = patches)

        # ---- 2.5 Add z_cond tokens (concatenated, not added) ----
        # Concatenation along the feature dimension forces the model to
        # explicitly process the channel corruption information, unlike
        # element-wise addition which the model can easily ignore.
        if z_cond is not None:
            z_cond_tokens = self.cond_patch_embed(z_cond)  # [B, N, D]
            x = th.cat([x, z_cond_tokens], dim=-1)          # [B, N, 2D]
            x = self.cond_proj(x)                            # [B, N, D]

        # ---- 2.6 Position embedding AFTER fusion (DSC v2.0 spec) ----
        # Positional encoding is applied to the fused token sequence so that
        # spatial structure is shared across both main and condition tokens.
        x = self.pos_embed(x)

        # ---- 3. DiT Blocks ----
        for block in self.blocks:
            x = block(x, c)

        # ---- 4. Output: unpatchify → velocity ----
        v_z = self.final_layer(x, H, W)  # [B, 4, H, W]

        return v_z

    def compute_loss(self, v_z_pred, z_hat, z_0, t):
        """Compute DSC v2.2 anchored velocity MSE loss.

        L = MSE(v_pred, (z₀ - z_hat)/(1-t))

        The 1/(1-t) amplification gives the DiT a strong learning signal
        (v2.2; residual target in v2.1 left the DiT at Δ≈0).

        Args:
            v_z_pred: [B, 4, H, W] predicted latent velocity
            z_hat:    [B, 4, H, W] received (channel-corrupted) latent
            z_0:      [B, 4, H, W] clean latent
            t:        [B] or scalar anchored flow time t_match

        Returns:
            dict with 'loss' (MSE)
        """
        t_reshape = t.view(-1, 1, 1, 1) if isinstance(t, th.Tensor) and t.dim() >= 1 \
            else t
        target = (z_0 - z_hat) / (1.0 - t_reshape)
        loss = F.mse_loss(v_z_pred, target)
        return {"loss": loss, "mse": loss.detach()}


# ================================================================
#  Quick test
# ================================================================

if __name__ == "__main__":
    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"Testing DiTModelLatent on {device}...")

    model = DiTModelLatent(
        latent_size=32, in_channels=4,
        patch_size=2, hidden_size=512,
        depth=14, num_heads=8, mlp_ratio=4.0,
        snr_cond=True,
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params:  {total:,}")
    print(f"Trainable:     {trainable:,}")

    # Test forward
    B = 2
    z_t = th.randn(B, 4, 32, 32, device=device)
    t = th.randint(0, 1000, (B,), device=device)
    snr = th.rand(B, device=device) * 30 - 5

    with th.no_grad():
        v_z = model(z_t, t, snr_db=snr)
        print(f"v_z shape: {v_z.shape}  range=[{v_z.min():.3f}, {v_z.max():.3f}]")

    # Test loss (v2.2 velocity target: v = (z_0 - z_hat)/(1-t))
    z_hat = z_t + 0.2 * th.randn_like(z_t)  # mock channel-corrupted latent
    z_0 = th.randn_like(z_t) * 0.5
    t_test = th.full((B,), 0.7)
    losses = model.compute_loss(v_z, z_hat, z_0, t_test)
    print(f"Loss: {losses['loss'].item():.4f}")

    # Test without SNR conditioning
    v_z_no_snr = model(z_t, t, snr_db=None)
    print(f"Without SNR: {v_z_no_snr.shape}")

    # Params comparison with DiTModelJoint
    from diffusion_dit_joint import DiTModelJoint
    joint_model = DiTModelJoint(
        image_size=256, in_channels=3, out_channels=3,
        sem_dim=512, snr_cond=True,
        patch_size=8, depth=14, hidden_size=512, num_heads=8,
    ).to(device)
    joint_total = sum(p.numel() for p in joint_model.parameters())

    print(f"\nParameter comparison:")
    print(f"  DiTModelJoint (CLIP):  {joint_total:,}")
    print(f"  DiTModelLatent (VAE):  {total:,}")
    print(f"  Savings:               {joint_total - total:,} ({100*(joint_total-total)/joint_total:.1f}%)")

    # Timing
    import time
    model.eval()
    with th.no_grad():
        t0 = time.time()
        for _ in range(50):
            _ = model(z_t, t, snr_db=snr)
        t1 = time.time()
    print(f"\nInference: {(t1-t0)/50*1000:.1f} ms/step (batch=2)")
    print(f"  (256 tokens, vs 1024 for pixel-space DiT)")

    print("\n[PASS] DiTModelLatent OK — ready for VAE-based training!")

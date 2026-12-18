import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
"""
Joint Semantic-Pixel Diffusion Transformer (DiTJoint) for LDSC v2.

The semantic token s_t is no longer a conditioning signal — it is part of the
JOINT STATE z_t = [x_t, s_t] that evolves through the flow matching process.

Architecture:
  - x_t: [B, 3, 256, 256] noisy image (standard flow)
  - s_t: [B, 512] noisy CLIP token (linear interp: (1-t)·s₀ + t·s_hat)
  - s_t is projected to hidden_size and concatenated as an extra "semantic token"
    alongside N=1024 image patch tokens → [B, 1025, D]
  - All tokens pass through DiT blocks with adaLN-Zero conditioning (time + SNR)
  - Output heads:
      * Image head: unpatchify N tokens → v_x [B, 3, 256, 256]
      * Semantic head: linear projection of the extra token → v_s [B, 512]

Training targets (velocity field):
  - v_x = ε_x - x₀   (standard flow matching velocity)
  - v_s = s_hat - s₀  (semantic correction: direction from clean to received)

Inference reconstruction (single-step):
  - x_t = t · ε_x                    (pure noise scaled by flow time)
  - s_t = s_hat                       (received noisy CLIP token)
  - v_x, v_s = model(x_t, s_t, t)
  - x̂₀ = clamp(x_t - t · v_x, -1, 1)
  - ŝ₀ = s_t - t · v_s              (denoised CLIP token for HARQ)

Key advantage over v1 (DiTModel):
  1. Semantic token is part of the state — the model can directly observe it
  2. The model also denoises the CLIP token (ŝ₀ output) → closing the loop
  3. Training- inference gap reduced: s_t is always observable in both phases
"""

import math
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from diffusion_dit import PatchEmbed, PositionEmbedding, DiTBlock, FinalLayer, SemanticProjection
from nn_utils import timestep_embedding


class DiTModelJoint(nn.Module):
    """Joint Semantic-Pixel Diffusion Transformer.

    Processes x_t (noisy image) and s_t (noisy semantic token) as a joint state.
    The semantic token is treated as an extra token in the transformer sequence,
    NOT as conditioning.

    Args:
        image_size: input image resolution (default 256)
        in_channels: input channels (3 for RGB)
        out_channels: output channels (3 for v_x)
        patch_size: image patch size (default 8)
        depth: number of DiT blocks (default 14)
        hidden_size: token embedding dimension (default 512)
        num_heads: number of attention heads (default 8)
        mlp_ratio: MLP hidden dimension ratio (default 4.0)
        sem_dim: CLIP semantic token dimension (512)
        snr_cond: whether to add SNR conditioning to time embedding
    """

    def __init__(
        self,
        image_size=256,
        in_channels=3,
        model_channels=64,  # kept for interface compat, unused
        out_channels=3,
        num_res_blocks=2,  # kept for interface compat, unused
        attention_resolutions=(32, 16, 8),  # kept for compat
        channel_mult=(1, 2, 4, 8),  # kept for compat
        sem_dim=512,
        dropout=0.0,
        use_scale_shift_norm=True,
        conv_resample=True,
        dims=2,
        use_checkpoint=False,
        num_heads=8,
        num_head_channels=-1,
        num_heads_upsample=-1,
        resblock_updown=True,
        use_new_attention_order=False,
        snr_cond=False,
        num_res_blocks_enc=None,
        # DiT-specific:
        patch_size=8,
        depth=14,
        hidden_size=512,
        mlp_ratio=4.0,
        # Joint-specific:
        sem_loss_weight=0.1,  # λ in L = L_x + λ·L_s
    ):
        super().__init__()

        self.image_size = image_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.snr_cond = snr_cond
        self.sem_dim = sem_dim
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.depth = depth
        self.sem_loss_weight = sem_loss_weight

        num_patches = (image_size // patch_size) ** 2  # 1024 for 256/8

        # --- Patch Embed (image → tokens) ---
        self.patch_embed = PatchEmbed(patch_size, in_channels, hidden_size)

        # --- Position Embed (learned, for image patches only) ---
        self.pos_embed = PositionEmbedding(num_patches, hidden_size)

        # --- Semantic State Projection (s_t → token) ---
        # Projects 512-dim CLIP token to hidden_size for concatenation
        self.sem_state_proj = nn.Sequential(
            nn.Linear(sem_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        # Extra learned position embedding for the semantic token
        self.sem_pos_embed = nn.Parameter(th.zeros(1, 1, hidden_size))
        nn.init.normal_(self.sem_pos_embed, std=0.02)

        # --- Time Embedding ---
        time_embed_dim_raw = hidden_size // 4  # 128 for hidden_size=512
        time_embed_dim_proj = hidden_size
        self.time_embed = nn.Sequential(
            nn.Linear(time_embed_dim_raw, time_embed_dim_proj),
            nn.SiLU(),
            nn.Linear(time_embed_dim_proj, time_embed_dim_proj),
        )

        # --- SNR Embedding (optional, replaces semantic in conditioning) ---
        if snr_cond:
            self.snr_embed = nn.Sequential(
                nn.Linear(time_embed_dim_raw, time_embed_dim_proj),
                nn.SiLU(),
                nn.Linear(time_embed_dim_proj, time_embed_dim_proj),
            )
        else:
            self.snr_embed = None

        # NOTE: No SemanticProjection is needed here —
        # the semantic token is part of the state, not conditioning.

        # --- DiT Blocks ---
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, hidden_size, mlp_ratio)
            for _ in range(depth)
        ])

        # --- Image Output Head (unpatchify → v_x) ---
        self.final_layer = FinalLayer(hidden_size, patch_size, out_channels)

        # --- Semantic Output Head (token → v_s) ---
        # Predicts the semantic velocity: v_s = s_hat - s_0 (direction)
        self.semantic_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, sem_dim),
        )
        # Zero-init the semantic head output for stable training start
        nn.init.zeros_(self.semantic_head[-1].weight)
        nn.init.zeros_(self.semantic_head[-1].bias)

        # --- Initialize weights ---
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize weights following DiT principles."""
        nn.init.normal_(self.patch_embed.proj.weight, std=0.02)
        if self.patch_embed.proj.bias is not None:
            nn.init.constant_(self.patch_embed.proj.bias, 0)
        nn.init.normal_(self.pos_embed.pos_embed, std=0.02)

    def forward(self, x, timesteps, sem_tokens=None, snr_db=None, sem_state=None):
        """Forward pass — joint state processing.

        Args:
            x:          [B, 3, H, W] noisy image (part of joint state)
            timesteps:  [B] diffusion timestep (int)
            sem_tokens: [B, D] semantic tokens — used as STATE (not conditioning)
            snr_db:     scalar or [B] channel SNR in dB
            sem_state:  alias for sem_tokens (for interface flexibility)

        Returns:
            v_x: [B, 3, H, W] predicted pixel velocity
            v_s: [B, D] predicted semantic velocity (denoising direction)
        """
        B, C, H, W = x.shape
        device = x.device

        # Resolve semantic state input
        s = sem_tokens if sem_tokens is not None else sem_state

        # ---- 1. Conditioning: time + SNR only (no semantic projection) ----
        t_embed = timestep_embedding(timesteps, self.hidden_size // 4)
        t_embed = self.time_embed(t_embed)  # [B, hidden_size]

        if snr_db is not None and self.snr_embed is not None:
            if not isinstance(snr_db, th.Tensor):
                snr_db = th.full((B,), snr_db, device=device, dtype=th.float)
            elif snr_db.dim() == 0:
                snr_db = snr_db.unsqueeze(0).expand(B)
            s_embed = self.snr_embed(timestep_embedding(snr_db, self.hidden_size // 4))
            t_embed = t_embed + s_embed

        c = t_embed  # [B, hidden_size] — pure time+SNR conditioning

        # ---- 2. Patchify image → patch tokens ----
        x = self.patch_embed(x)      # [B, N, D]
        x = self.pos_embed(x)        # + learned position embedding

        # ---- 3. Project and append semantic token ----
        if s is not None:
            s_token = self.sem_state_proj(s)         # [B, D]
            s_token = s_token.unsqueeze(1)            # [B, 1, D]
            s_token = s_token + self.sem_pos_embed    # position embed
            x = th.cat([x, s_token], dim=1)           # [B, N+1, D]

        # ---- 4. DiT Blocks (all tokens interact through self-attention) ----
        for block in self.blocks:
            x = block(x, c)

        # ---- 5. Split outputs ----
        if s is not None:
            x_img = x[:, :-1, :]      # [B, N, D] — image patch tokens
            x_sem = x[:, -1, :]       # [B, D] — semantic token
        else:
            x_img = x
            x_sem = None

        # ---- 6. Image velocity head ----
        v_x = self.final_layer(x_img, H, W)  # [B, 3, H, W]

        # ---- 7. Semantic velocity head ----
        if x_sem is not None:
            v_s = self.semantic_head(x_sem)   # [B, sem_dim]
        else:
            v_s = th.zeros(B, self.sem_dim, device=device)

        return v_x, v_s

    def compute_joint_loss(self, v_x_pred, v_s_pred, noise_x, x_0, s_hat, s_0):
        """Compute joint pixel + semantic loss.

        L = MSE(v_x_pred, ε_x - x₀) + λ · MSE(v_s_pred, s_hat - s₀)

        Args:
            v_x_pred: [B, 3, H, W] predicted pixel velocity
            v_s_pred: [B, D] predicted semantic velocity
            noise_x:  [B, 3, H, W] pixel noise ε_x
            x_0:      [B, 3, H, W] clean image
            s_hat:    [B, D] received (JSCC-corrupted) CLIP token
            s_0:      [B, D] clean CLIP token

        Returns:
            dict with keys 'loss', 'loss_x', 'loss_s'
        """
        # Pixel velocity target: v_x_target = ε_x - x₀
        v_x_target = noise_x - x_0
        loss_x = F.mse_loss(v_x_pred, v_x_target)

        # Semantic velocity target: v_s_target = s_hat - s₀
        v_s_target = s_hat - s_0
        loss_s = F.mse_loss(v_s_pred, v_s_target)

        loss = loss_x + self.sem_loss_weight * loss_s

        return {
            "loss": loss,
            "loss_x": loss_x.detach(),
            "loss_s": loss_s.detach(),
        }


# ================================================================
#  Quick test
# ================================================================

if __name__ == "__main__":
    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"Testing DiTModelJoint on {device}...")

    model = DiTModelJoint(
        image_size=256, in_channels=3, out_channels=3,
        sem_dim=512, snr_cond=True,
        patch_size=8, depth=14, hidden_size=512, num_heads=8, mlp_ratio=4.0,
        sem_loss_weight=0.1,
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params:  {total:,}")
    print(f"Trainable:     {trainable:,}")

    # Test forward
    B = 2
    x_t = th.randn(B, 3, 256, 256, device=device)
    s_t = th.randn(B, 512, device=device)
    t = th.randint(0, 1000, (B,), device=device)
    snr = th.rand(B, device=device) * 30 - 5

    with th.no_grad():
        v_x, v_s = model(x_t, t, sem_tokens=s_t, snr_db=snr)
        print(f"v_x shape: {v_x.shape}  range=[{v_x.min():.3f}, {v_x.max():.3f}]")
        print(f"v_s shape: {v_s.shape}  range=[{v_s.min():.3f}, {v_s.max():.3f}]")

    # Test joint loss
    noise_x = th.randn_like(x_t)
    x_0 = th.randn_like(x_t) * 0.5
    s_hat = th.randn(B, 512, device=device)
    s_0 = th.randn(B, 512, device=device)

    losses = model.compute_joint_loss(v_x, v_s, noise_x, x_0, s_hat, s_0)
    print(f"Loss_x: {losses['loss_x'].item():.4f}")
    print(f"Loss_s: {losses['loss_s'].item():.4f}")
    print(f"Total:  {losses['loss'].item():.4f}")

    # Test without semantic state (unconditional / fallback)
    v_x_u, v_s_u = model(x_t, t, sem_tokens=None, snr_db=snr)
    print(f"\nUnconditional mode:")
    print(f"  v_x: {v_x_u.shape}, v_s: {v_s_u.shape} (should be zeros)")

    # Timing
    import time
    model.eval()
    with th.no_grad():
        t0 = time.time()
        for _ in range(20):
            _ = model(x_t, t, sem_tokens=s_t, snr_db=snr)
        t1 = time.time()
    print(f"\nInference: {(t1-t0)/20*1000:.1f} ms/step (batch=2)")

    print("\n[PASS] DiTModelJoint forward + loss OK")

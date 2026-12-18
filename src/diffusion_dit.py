"""
Diffusion Transformer (DiT) for LDSC — v1: adaLN-Zero Backbone.

Replaces FiLMUNetModel with a Transformer-based architecture (Peebles & Xie 2023).
Semantic communication context:
  - Input: noisy image x_t ∈ [B, 3, 256, 256]
  - Condition: CLIP token s_hat ∈ [B, 512] + diffusion timestep t + SNR dB
  - Output: predicted noise ε_θ ∈ [B, 3, 256, 256]

Key design choices:
  1. adaLN-Zero: condition predicts LayerNorm scale/shift + residual gates
  2. Condition fusion: t_embed + s_embed (simple addition, both 512-dim)
  3. No cross-attention: conditioning via modulation is sufficient and efficient
  4. Learned position embeddings for 1024 patch tokens (patch_size=8)

Architecture layout:
  PatchEmbed → [B, 1024, 512] → PositionEmbed → DiTBlock × 14 → Unpatchify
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

from nn_utils import timestep_embedding, zero_module


# ================================================================
#  Patch Embedding
# ================================================================

class PatchEmbed(nn.Module):
    """2D Image → Non-overlapping Patch Token Sequence.

    [B, 3, H, W] → [B, N, D] via Conv2d with kernel=stride=patch_size.
    """

    def __init__(self, patch_size=8, in_channels=3, hidden_size=512, bias=True):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_channels, hidden_size,
                              kernel_size=patch_size, stride=patch_size, bias=bias)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, \
            f"Image size ({H}×{W}) must be divisible by patch_size ({self.patch_size})"
        x = self.proj(x)  # [B, D, H/p, W/p]
        x = x.flatten(2).transpose(1, 2)  # [B, N, D] where N = (H/p)*(W/p)
        return x


# ================================================================
#  Position Embedding (learned)
# ================================================================

class PositionEmbedding(nn.Module):
    """Learned position embeddings for patch tokens."""

    def __init__(self, num_patches, hidden_size):
        super().__init__()
        self.pos_embed = nn.Parameter(th.zeros(1, num_patches, hidden_size))

    def forward(self, x):
        return x + self.pos_embed


# ================================================================
#  DiT Block with adaLN-Zero
# ================================================================

class DiTBlock(nn.Module):
    """Transformer block with adaptive layer norm zero-initialized conditioning.

    Condition vector c ∈ [B, D_cond] predicts 6 parameter sets per block:
      scale_1, shift_1  →  LayerNorm before Attention
      gate_1            →  Attention residual gating (zero-init)
      scale_2, shift_2  →  LayerNorm before MLP
      gate_2            →  MLP residual gating (zero-init)

    The gate zero-init means the block initializes as identity —
    crucial for stable training of deep transformers.
    """

    def __init__(self, hidden_size, num_heads, cond_dim, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden_size),
        )

        # adaLN-Zero: condition → 6 × hidden_size parameters
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, 6 * hidden_size, bias=True),
        )
        # Zero-init the linear layer so gates start as 0
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x, c):
        """Args:
            x: [B, N, D] patch tokens
            c: [B, D_cond] conditioning vector
        Returns:
            x: [B, N, D] after block
        """
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)

        # Attention path
        x_norm = self.norm1(x)
        scale = scale_msa.unsqueeze(1)   # [B, 1, D]
        shift = shift_msa.unsqueeze(1)
        x_attn = self.attn(x_norm * (1 + scale) + shift,  # adaLN
                           x_norm * (1 + scale) + shift,
                           x_norm * (1 + scale) + shift,
                           need_weights=False)[0]
        x = x + gate_msa.unsqueeze(1) * x_attn  # zero-init gate

        # MLP path
        x_norm = self.norm2(x)
        scale = scale_mlp.unsqueeze(1)
        shift = shift_mlp.unsqueeze(1)
        x_mlp = self.mlp(x_norm * (1 + scale) + shift)
        x = x + gate_mlp.unsqueeze(1) * x_mlp  # zero-init gate

        return x


# ================================================================
#  Final Layer: norm → linear → unpatchify
# ================================================================

class FinalLayer(nn.Module):
    """LayerNorm → Linear → Unpatchify.

    Learns the final transformation from patch tokens back to pixel space.
    The linear layer is zero-initialized so the model starts predicting zeros.
    """

    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        nn.init.zeros_(self.linear.weight)  # zero-init: start output as zeros
        nn.init.zeros_(self.linear.bias)

        self.patch_size = patch_size
        self.out_channels = out_channels

    def unpatchify(self, x, H, W):
        """Convert [B, N, patch_size² * out_channels] → [B, out_channels, H, W]."""
        p = self.patch_size
        h, w = H // p, W // p
        B, N, D = x.shape
        assert N == h * w, f"Expected {h*w} patches, got {N}"

        x = x.reshape(B, h, w, p, p, self.out_channels)
        x = x.permute(0, 5, 1, 3, 2, 4).contiguous()  # [B, C, h, p, w, p]
        x = x.reshape(B, self.out_channels, h * p, w * p)
        return x

    def forward(self, x, H, W):
        x = self.norm_final(x)
        x = self.linear(x)       # [B, N, p²·C]
        x = self.unpatchify(x, H, W)
        return x


# ================================================================
#  Semantic Projection (same as in UNet — CLIP token → embed)
# ================================================================

class SemanticProjection(nn.Module):
    """Project 512-dim CLIP token to conditioning space."""

    def __init__(self, sem_dim: int = 512, embed_dim: int = 512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(sem_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
            nn.SiLU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, s: th.Tensor) -> th.Tensor:
        return self.proj(s)  # [B, embed_dim]


# ================================================================
#  Full DiT Model
# ================================================================

class DiTModel(nn.Module):
    """Diffusion Transformer with adaLN-Zero conditioning.

    Args:
        image_size:       input image resolution (assumed square, default 256)
        in_channels:      input channels (3 for RGB)
        model_channels:   base channel count (NOT used in DiT, kept for interface compat)
        out_channels:     output channels (3 for noise prediction)
        num_res_blocks:   NOT used (DiT uses `depth` instead, kept for interface compat)
        attention_resolutions: NOT used (DiT does full self-attention)
        channel_mult:     NOT used (DiT has uniform hidden_size)
        sem_dim:          CLIP semantic token dimension (512)
        dropout:          NOT used (DiT uses LayerNorm + residual, no dropout)
        use_scale_shift_norm: NOT used (DiT uses adaLN-Zero)
        num_heads:        number of attention heads (default 8)
        num_head_channels: NOT used (each head dim = hidden_size // num_heads)
        resblock_updown:  NOT used
        use_checkpoint:   NOT used (gradient checkpointing not yet implemented)
        snr_cond:         whether to add SNR conditioning to time embedding

    DiT-specific args:
        patch_size:       image patch size (default 8)
        depth:            number of DiT blocks (default 14)
        hidden_size:      token embedding dimension (default 512)
        mlp_ratio:        MLP hidden dimension ratio (default 4.0)
    """

    def __init__(self, image_size=256, in_channels=3, model_channels=64, out_channels=3,
                 num_res_blocks=2, attention_resolutions=(32, 16, 8), channel_mult=(1, 2, 4, 8),
                 sem_dim=512, dropout=0.0, use_scale_shift_norm=True,
                 conv_resample=True, dims=2, use_checkpoint=False,
                 num_heads=8, num_head_channels=-1, num_heads_upsample=-1,
                 resblock_updown=True, use_new_attention_order=False,
                 snr_cond=False, num_res_blocks_enc=None,
                 # DiT-specific:
                 patch_size=8, depth=14, hidden_size=512, mlp_ratio=4.0):
        super().__init__()

        # Stored for interface compatibility — not functionally used
        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.snr_cond = snr_cond
        self.sem_dim = sem_dim
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.depth = depth

        # --- Patch Embed ---
        self.patch_embed = PatchEmbed(patch_size, in_channels, hidden_size)

        # --- Position Embed ---
        num_patches = (image_size // patch_size) ** 2
        self.pos_embed = PositionEmbedding(num_patches, hidden_size)

        # --- Time Embedding ---
        # model_channels is NOT used in DiT, but we keep the name for compatibility.
        # We use hidden_size // 4 as the raw sine embedding dim, then project up.
        time_embed_dim_raw = hidden_size // 4  # 128 for hidden_size=512
        time_embed_dim_proj = hidden_size      # 512 for hidden_size=512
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

        # --- Semantic Projection ---
        self.semantic_proj = SemanticProjection(sem_dim, hidden_size)

        # --- DiT Blocks ---
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, hidden_size, mlp_ratio)
            for _ in range(depth)
        ])

        # --- Final Layer ---
        self.final_layer = FinalLayer(hidden_size, patch_size, out_channels)

        # Initialization: apply DiT-specific init
        self.initialize_weights()

    def initialize_weights(self):
        """Initialize weights following DiT (Peebles & Xie 2023) principles."""
        # Patch embed: linear layer (Conv2d) — normal init
        nn.init.normal_(self.patch_embed.proj.weight, std=0.02)
        if self.patch_embed.proj.bias is not None:
            nn.init.constant_(self.patch_embed.proj.bias, 0)

        # Position embed: normal init
        nn.init.normal_(self.pos_embed.pos_embed, std=0.02)

        # Time embed: standard linear init (default)
        # SNR embed: standard linear init (default)
        # Semantic proj: standard linear init (default)

        # DiT blocks: already zero-init for adaLN modulation (in DiTBlock)
        # Final layer: already zero-init (in FinalLayer)

    def forward(self, x, timesteps, sem_tokens=None, snr_db=None):
        """Forward pass — same interface as FiLMUNetModel.

        Args:
            x:          [B, 3, H, W] noisy image (after SNR-aligned diffusion)
            timesteps:  [B] diffusion timestep (int)
            sem_tokens: [B, 512] CLIP semantic tokens (or None for unconditional)
            snr_db:     scalar or [B] channel SNR in dB (None = no channel cond)

        Returns:
            output: [B, 3, H, W] predicted noise
        """
        B, C, H, W = x.shape
        device = x.device

        # ---- 1. Timestep embedding ----
        t_embed = timestep_embedding(timesteps, self.hidden_size // 4)
        t_embed = self.time_embed(t_embed)  # [B, hidden_size]

        # ---- 2. SNR embedding (optional, added to time) ----
        if snr_db is not None and self.snr_embed is not None:
            if not isinstance(snr_db, th.Tensor):
                snr_db = th.full((B,), snr_db, device=device, dtype=th.float)
            elif snr_db.dim() == 0:
                snr_db = snr_db.unsqueeze(0).expand(B)
            s_embed = self.snr_embed(timestep_embedding(snr_db, self.hidden_size // 4))
            t_embed = t_embed + s_embed

        # ---- 3. Semantic embedding ----
        if sem_tokens is not None:
            s_embed = self.semantic_proj(sem_tokens)  # [B, hidden_size]
        else:
            s_embed = th.zeros_like(t_embed)

        # ---- 4. Fused conditioning ----
        c = t_embed + s_embed  # [B, hidden_size]

        # ---- 5. Patchify ----
        x = self.patch_embed(x)  # [B, N, D]
        x = self.pos_embed(x)    # + learned position embedding

        # ---- 6. DiT Blocks ----
        for block in self.blocks:
            x = block(x, c)

        # ---- 7. Unpatchify ----
        x = self.final_layer(x, H, W)  # [B, C, H, W]

        return x


# ================================================================
#  Helper: count DiT parameters
# ================================================================

def count_dit_params(depth=14, hidden_size=512, num_heads=8, patch_size=8,
                      image_size=256, in_channels=3, out_channels=3, mlp_ratio=4.0):
    """Compute parameter count for a given DiT config without instantiating the model.

    Useful for exploring the design space before building the full model.
    """
    # Patch embed: Conv2d(in=3, out=512, k=8, s=8) → 3*512*64 + 512
    patch_params = in_channels * hidden_size * patch_size * patch_size + hidden_size

    # Position embed: N × D = (256/8)^2 * 512
    num_patches = (image_size // patch_size) ** 2
    pos_params = num_patches * hidden_size

    # Time embed: MLP(128→512→512)
    time_embed_dim_raw = hidden_size // 4
    time_params = time_embed_dim_raw * hidden_size + hidden_size  # first linear
    time_params += hidden_size * hidden_size + hidden_size       # second linear

    # Semantic proj: 3× MLP (512→512, 512→512, 512→512)
    sem_params = 3 * (hidden_size * hidden_size + hidden_size)

    # Per DiT block:
    #   LayerNorm(no affine) = 0
    #   MHA: QKV = 3 * D * D, Output = D * D
    #   MLP:  D * 4D + 4D * D = 8D² + 2D
    #   adaLN: 1 linear + 1 SiLU (negligible)
    d = hidden_size
    mha_params = 4 * d * d  # QKV + output proj
    mlp_params = 2 * d * d * mlp_ratio + d * mlp_ratio * d  # in + out
    adaln_params = d * (6 * d) + (6 * d)  # linear
    block_params = mha_params + mlp_params + adaln_params
    block_params += d + d  # biases
    total_block_params = block_params * depth

    # Final layer: LayerNorm(no affine) + Linear(D → p²·C)
    final_params = hidden_size * (patch_size * patch_size * out_channels) + \
                   (patch_size * patch_size * out_channels)

    total = patch_params + pos_params + time_params + sem_params + total_block_params + final_params
    return total


if __name__ == "__main__":
    # Quick test
    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"Testing DiTModel on {device}...")

    model = DiTModel(
        image_size=256, in_channels=3, out_channels=3,
        sem_dim=512, snr_cond=True,
        patch_size=8, depth=14, hidden_size=512, num_heads=8, mlp_ratio=4.0,
    ).to(device)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total:,}")
    print(f"Trainable:    {trainable:,}")

    # Theoretical count
    th_count = count_dit_params()
    print(f"Theoretical:  {th_count:,}")

    # Test forward pass
    x = th.randn(2, 3, 256, 256, device=device)
    t = th.randint(0, 1000, (2,), device=device)
    s = th.randn(2, 512, device=device)
    snr = th.rand(2, device=device) * 30 - 5

    with th.no_grad():
        out = model(x, t, sem_tokens=s, snr_db=snr)
        print(f"Input:  {x.shape}")
        print(f"Output: {out.shape}")
        print(f"Range:  [{out.min():.4f}, {out.max():.4f}]")

    # Test without SNR conditioning
    model_no_snr = DiTModel(
        image_size=256, in_channels=3, out_channels=3,
        sem_dim=512, snr_cond=False,
        patch_size=8, depth=14, hidden_size=512, num_heads=8,
    ).to(device)
    with th.no_grad():
        out2 = model_no_snr(x, t, sem_tokens=s)
        print(f"\nWithout SNR cond: {out2.shape}")

    # Test inference speed
    import time
    model.eval()
    with th.no_grad():
        t0 = time.time()
        for _ in range(20):
            _ = model(x, t, sem_tokens=s, snr_db=snr)
        t1 = time.time()
        print(f"\nInference: {(t1-t0)/20*1000:.1f} ms/step (batch=2)")

    print("\n[PASS] DiTModel forward pass OK")

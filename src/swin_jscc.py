"""
SwinJSCC for LDSC — v1: Swin Transformer with shifted window attention.

Architecture differences from the existing Transformer JSCC:
                                           TF-JSCC (当前)        SwinJSCC (本文件)
  ─────────────────────────────────────────────────────────────────
  Token arrangement          1D sequence (8 patches)      2D grid (16x32)
  Attention type             Global (all-to-all)          Window (local)
  Window shift               N/A                         Shifted between layers
  Hierarchical stages        Single-scale                 Multi-scale (patch merge)
  Attention tokens           9                           Stage1:128 -> Stage2:32
  SNR conditioning           CLS token addition          Broadcast to all tokens

Reference: SwinJSCC (Xu et al., IEEE TCOM 2024), Swin Transformer (Liu et al., ICCV 2021)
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


# ================================================================
#  SNR Embedding
# ================================================================

class SNREmbedding(nn.Module):
    """Map SNR (dB) to a learnable embedding for attention conditioning."""

    def __init__(self, hidden_dim: int, max_snr: float = 30.0, min_snr: float = -30.0):
        super().__init__()
        self.max_snr = max_snr
        self.min_snr = min_snr
        self.embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, snr_db):
        device = next(self.embed.parameters()).device
        if isinstance(snr_db, (int, float)):
            snr_db = th.tensor([snr_db], dtype=th.float, device=device)
        if snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0)
        if snr_db.dim() == 1:
            snr_db = snr_db.unsqueeze(-1)
        snr_db = snr_db.to(device)
        snr_norm = (snr_db.float() - self.min_snr) / (self.max_snr - self.min_snr + 1e-8)
        snr_norm = snr_norm * 2.0 - 1.0
        return self.embed(snr_norm)


# ================================================================
#  Window Utilities
# ================================================================

def window_partition(x, window_size):
    """[B, H, W, C] -> [B*nW, ws*ws, C]"""
    B, H, W, C = x.shape
    ws = window_size
    x = x.view(B, H // ws, ws, W // ws, ws, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, ws * ws, C)
    return windows


def window_reverse(windows, window_size, H, W, B):
    """[B*nW, ws*ws, C] -> [B, H, W, C]"""
    ws = window_size
    nW = (H // ws) * (W // ws)
    x = windows.view(B, H // ws, W // ws, ws, ws, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    x = x.view(B, H, W, -1)
    return x


def generate_attention_mask(H, W, window_size, shift_size, device):
    """Generate SW-MSA attention mask."""
    Hp = int(math.ceil(H / window_size)) * window_size
    Wp = int(math.ceil(W / window_size)) * window_size
    img_mask = th.zeros((1, Hp, Wp, 1), device=device)
    h_slices = (slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None))
    w_slices = (slice(0, -window_size),
                slice(-window_size, -shift_size),
                slice(-shift_size, None))
    cnt = 0
    for h in h_slices:
        for w in w_slices:
            img_mask[:, h, w, :] = cnt
            cnt += 1
    mask_windows = window_partition(img_mask, window_size)  # [nW, ws*ws, 1]
    mask_windows = mask_windows.squeeze(-1).unsqueeze(1)  # [nW, 1, ws*ws]
    attn_mask = mask_windows - mask_windows.transpose(1, 2)
    attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0))
    attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0))
    return attn_mask  # [nW, ws*ws, ws*ws]


# ================================================================
#  Window-based Multi-head Self-Attention
# ================================================================

class WindowAttention(nn.Module):
    """Window-based MSA with relative position bias."""

    def __init__(self, dim, num_heads=8, window_size=(8, 4)):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

        # Relative position bias: [2*ws-1, 2*ws-1, nH]
        self.relative_position_bias_table = nn.Parameter(
            th.zeros((2 * window_size - 1) ** 2, num_heads))

        # Pre-compute relative position index
        coords_h = th.arange(window_size)
        coords_w = th.arange(window_size)
        coords = th.stack(th.meshgrid(coords_h, coords_w, indexing='ij'))
        coords_flatten = coords.flatten(1)
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size - 1
        relative_coords[:, :, 1] += window_size - 1
        relative_coords[:, :, 0] *= 2 * window_size - 1
        relative_position_index = relative_coords.sum(-1)
        self.register_buffer("relative_position_index", relative_position_index)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=.02)

    def forward(self, x, mask=None):
        """Args:
            x:    [B*nW, N, C]   (N = ws*ws)
            mask: [nW, N, N] or None
        Returns:
            x:    [B*nW, N, C]
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q * self.scale) @ k.transpose(-2, -1)

        # Add relative position bias
        rpi = self.relative_position_index.view(-1)
        rel_bias = self.relative_position_bias_table[rpi]
        rel_bias = rel_bias.view(self.window_size ** 2, self.window_size ** 2, -1)
        rel_bias = rel_bias.permute(2, 0, 1).unsqueeze(0)
        attn = attn + rel_bias

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)

        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        return x


# ================================================================
#  Swin Transformer Block (W-MSA / SW-MSA)
# ================================================================

class SwinBlock(nn.Module):
    """One Swin Transformer block (either W-MSA or SW-MSA)."""

    def __init__(self, dim, num_heads=8, window_size=(8, 4), shift_size=0, mlp_ratio=4.0):
        super().__init__()
        self.dim = dim
        self.shift_size = shift_size
        self.window_size = window_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, num_heads, window_size)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
        )

    def forward(self, x, H, W):
        """Args:
            x: [B, L, C] where L = H*W
        Returns:
            x: [B, L, C]
        """
        B, L, C = x.shape
        shortcut = x
        x = self.norm1(x).view(B, H, W, C)

        # Cyclic shift for SW-MSA
        if self.shift_size > 0:
            shifted_x = th.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
            attn_mask = generate_attention_mask(H, W, self.window_size, self.shift_size, x.device)
        else:
            shifted_x = x
            attn_mask = None

        # Window partition -> Attention -> Reverse
        x_windows = window_partition(shifted_x, self.window_size)
        attn_windows = self.attn(x_windows, mask=attn_mask)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W, B)

        # Reverse shift
        if self.shift_size > 0:
            x = th.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, L, C)
        x = shortcut + x

        # MLP
        shortcut = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = shortcut + x
        return x


# ================================================================
#  Patch Merging (downsample 2x)
# ================================================================

class PatchMerging(nn.Module):
    """2x2 neighbor concat -> Linear(4C -> 2C)."""

    def __init__(self, dim):
        super().__init__()
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = nn.LayerNorm(4 * dim)

    def forward(self, x, H, W):
        B, L, C = x.shape
        assert H % 2 == 0 and W % 2 == 0
        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = th.cat([x0, x1, x2, x3], dim=-1).view(B, -1, 4 * C)
        x = self.norm(x)
        x = self.reduction(x)
        return x


# ================================================================
#  Patch Expanding (upsample 2x, reverse of merging)
# ================================================================

class PatchExpanding(nn.Module):
    """Upsample 2x with PixelShuffle, matching SwinJSCC official implementation.

    Official: Linear(C, 4*out_dim) + PixelShuffle(2)  where out_dim = C // 2.
    This properly interleaves channel activations into spatial positions.
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        out_dim = dim // 2
        self.expand = nn.Linear(dim, 4 * out_dim, bias=False)

    def forward(self, x, H, W):
        B, L, C = x.shape
        out_dim = self.dim // 2
        x = x.view(B, H, W, C)
        x = self.expand(x)  # [B, H, W, 4*out_dim]
        # PixelShuffle: [B, H, W, 4*out_dim] -> [B, H, W, 4, out_dim]
        #             -> permute -> [B, H, 2, W, 2, out_dim]
        #             -> [B, 2*H, 2*W, out_dim]
        x = x.view(B, H, W, 2, 2, out_dim)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        x = x.view(B, 2 * H, 2 * W, out_dim)
        return x.view(B, -1, out_dim)


# ================================================================
#  SwinJSCC Encoder
# ================================================================

class SwinJSCCEncoder(nn.Module):
    """Swin transformer JSCC encoder.

    Arranges 512-dim token as 1x16x32 grid -> stages with local window attention.
    """

    def __init__(self, in_channels=4, channel_uses=128, embed_dim=96,
                 depths=(2, 2), num_heads=(4, 6), window_size=(8, 8), mlp_ratio=4.0,
                 latent_spatial=32):
        super().__init__()
        self.in_channels = in_channels
        self.channel_uses = channel_uses
        self.embed_dim = embed_dim
        self.num_layers = len(depths)
        # Allow per-stage window_size via tuple, default broadcast
        if isinstance(window_size, int):
            window_sizes = [window_size] * self.num_layers
        else:
            window_sizes = list(window_size)

        self.internal_dim = 512
        self.latent_spatial = latent_spatial
        self.grid_h, self.grid_w = latent_spatial, latent_spatial  # latent spatial size

        # Patch embed: takes 2D latent grid directly
        # Input [B, in_channels, grid_h, grid_w] -> Conv2d -> [B, E, H', W']
        self.patch_embed = nn.Conv2d(self.in_channels, embed_dim, kernel_size=2, stride=2)
        self.patch_norm = nn.LayerNorm(embed_dim)

        # Position embedding
        num_patches = (self.grid_h // 2) * (self.grid_w // 2)  # 128 for 32->16
        self.pos_embed = nn.Parameter(th.zeros(1, num_patches, embed_dim))

        # SNR embedding
        self.snr_embed = SNREmbedding(embed_dim)

        # Swin stages: each stage is (blocks, merge_fn or None)
        self.stage_blocks = nn.ModuleList()
        self.stage_merges = nn.ModuleList()
        self.stage_resolutions = []  # (H, W) per stage

        current_dim = embed_dim
        H, W = self.grid_h // 2, self.grid_w // 2  # 16, 16

        for i_layer in range(self.num_layers):
            self.stage_resolutions.append((H, W))

            # Swin blocks (pair: W-MSA + SW-MSA)
            blocks = nn.ModuleList()
            ws = window_sizes[i_layer]
            for i_block in range(depths[i_layer]):
                shift_size = 0 if (i_block % 2 == 0) else ws // 2
                blocks.append(SwinBlock(
                    current_dim, num_heads=num_heads[i_layer],
                    window_size=ws, shift_size=shift_size,
                    mlp_ratio=mlp_ratio,
                ))
            self.stage_blocks.append(blocks)

            # Patch merging (not last layer)
            if i_layer < self.num_layers - 1:
                self.stage_merges.append(PatchMerging(current_dim))
                current_dim = current_dim * 2
                H, W = H // 2, W // 2
            else:
                self.stage_merges.append(nn.Identity())

        self.final_dim = current_dim
        final_H, final_W = self.stage_resolutions[-1]
        self.final_tokens = final_H * final_W

        # Output: [B, final_tokens * final_dim] -> [B, channel_uses]
        self.fc_out = nn.Linear(self.final_tokens * self.final_dim, channel_uses)
        self.power_norm = nn.BatchNorm1d(channel_uses, affine=False, track_running_stats=False)

        nn.init.trunc_normal_(self.pos_embed, std=.02)

    def forward(self, x, snr_db=None):
        """Encode [B, C, H, W] latent -> [B, channel_uses] channel symbols."""
        B = x.shape[0]

        # x is already 2D: [B, in_channels(4), grid_h(32), grid_w(32)]
        x = self.patch_embed(x)  # [B, E, 16, 16]
        H, W = x.shape[2], x.shape[3]
        x = x.flatten(2).transpose(1, 2)  # [B, 256, E]
        x = self.patch_norm(x)
        x = x + self.pos_embed

        # SNR conditioning
        if snr_db is not None:
            x = x + self.snr_embed(snr_db).unsqueeze(1)

        for i in range(self.num_layers):
            H_stage, W_stage = self.stage_resolutions[i]
            # Swin blocks
            for block in self.stage_blocks[i]:
                x = block(x, H_stage, W_stage)
            # Patch merge (skip for last stage)
            if i < self.num_layers - 1:
                x = self.stage_merges[i](x, H_stage, W_stage)
            elif isinstance(self.stage_merges[i], nn.Identity):
                pass

        # Flatten -> channel symbols
        z = self.fc_out(x.flatten(1))
        z = self.power_norm(z)
        return z


# ================================================================
#  SwinJSCC Decoder
# ================================================================

class SwinJSCCDecoder(nn.Module):
    """Swin transformer JSCC decoder.

    Reverses the encoder: [B, channel_uses] -> [B, C, H, W] latent.
    """

    def __init__(self, in_channels=4, channel_uses=128, embed_dim=96,
                 depths=(2, 2), num_heads=(4, 6), window_size=(8, 8), mlp_ratio=4.0,
                 latent_spatial=32):
        super().__init__()
        self.in_channels = in_channels
        self.channel_uses = channel_uses
        self.embed_dim = embed_dim
        self.num_layers = len(depths)
        # Allow per-stage window_size via tuple
        if isinstance(window_size, int):
            window_sizes = [window_size] * self.num_layers
        else:
            window_sizes = list(window_size)
        self.latent_spatial = latent_spatial
        self.grid_h, self.grid_w = latent_spatial, latent_spatial  # latent spatial size

        # Reconstruct encoder geometry to mirror
        final_enc_dim = embed_dim * (2 ** (self.num_layers - 1))
        # For 2 layers: embed_dim=96 -> stage1=96, stage2=192
        # Encoder: 32->16 (patch_embed) -> 8 (merge) for 2 layers
        # So decoder starts at 8x8 grid
        final_H = (self.grid_h // 2) // (2 ** (self.num_layers - 1))  # 16//2 = 8 for 2 layers
        final_W = (self.grid_w // 2) // (2 ** (self.num_layers - 1))  # 16//2 = 8 for 2 layers
        self.initial_tokens = final_H * final_W  # 64

        # Expand from channel symbols
        self.fc_in = nn.Linear(channel_uses, self.initial_tokens * final_enc_dim)

        # SNR embedding
        self.snr_embed = SNREmbedding(final_enc_dim)

        # Decoder stages (reverse order of encoder)
        self.decoder_blocks = nn.ModuleList()
        self.decoder_expands = nn.ModuleList()

        current_dim = final_enc_dim

        for i_layer in reversed(range(self.num_layers)):
            # Swin blocks for this decoder stage
            blocks = nn.ModuleList()
            ws = window_sizes[i_layer]
            for i_block in range(depths[i_layer]):
                shift_size = 0 if (i_block % 2 == 0) else ws // 2
                blocks.append(SwinBlock(
                    current_dim, num_heads=num_heads[i_layer],
                    window_size=ws, shift_size=shift_size,
                    mlp_ratio=mlp_ratio,
                ))
            self.decoder_blocks.append(blocks)

            # Patch expanding (not last decoder stage -> corresponds to inverse of merge)
            if i_layer > 0:
                expand = PatchExpanding(current_dim)
                self.decoder_expands.append(expand)
                current_dim = current_dim // 2

        self.final_dim = current_dim  # should == embed_dim

        # Final patch -> latent reconstruction
        # After decoder stages, we're at 16x16 grid with final_dim channels.
        # Two up-samplers in 2 layers: 8->16->32, each doubling spatial dim.
        # The last decoder stage processes at 16x16 grid.
        # We need to go from [B, 256, D] to [B, 4, 32, 32]
        patch_output_dims = self.in_channels * 2 * 2  # 16: each 2x2 patch reconstructs 4 chans
        self.fc_out = nn.Linear(self.final_dim, patch_output_dims)

    def forward(self, z_hat, snr_db=None):
        """Decode [B, channel_uses] -> [B, C, H, W] latent."""
        B = z_hat.shape[0]

        # Expand to initial feature map
        x = self.fc_in(z_hat).view(B, self.initial_tokens, -1)

        # SNR conditioning
        if snr_db is not None:
            x = x + self.snr_embed(snr_db).unsqueeze(1)

        # Decoder stages
        expand_idx = 0
        for i in range(self.num_layers):
            # Reverse index: blocks[i] corresponds to encoder stage (num_layers-1-i)
            rev_i = self.num_layers - 1 - i
            H_stage = (self.grid_h // 2) // (2 ** rev_i)
            W_stage = (self.grid_w // 2) // (2 ** rev_i)

            # Swin blocks
            for block in self.decoder_blocks[i]:
                x = block(x, H_stage, W_stage)

            # Expand to higher resolution (skip for last decoder stage)
            if expand_idx < len(self.decoder_expands):
                x = self.decoder_expands[expand_idx](x, H_stage, W_stage)
                expand_idx += 1

        # Final patch -> latent: [B, 256, final_dim] -> [B, 256, 16]
        patch_h = self.grid_h // 2  # 16
        patch_w = self.grid_w // 2  # 16
        x = self.fc_out(x)  # [B, 256, 16]
        # Reshape -> PixelShuffle: [B, 16, 16, 16] -> [B, 4, 32, 32]
        s_hat = x.transpose(1, 2).view(B, -1, patch_h, patch_w)
        s_hat = F.pixel_shuffle(s_hat, upscale_factor=2)
        return s_hat


# ================================================================
#  AWGN Channel
# ================================================================

class AWGNChannel(nn.Module):
    """Additive White Gaussian Noise channel."""

    def forward(self, z, snr_db):
        if isinstance(snr_db, (int, float)):
            snr_db = th.tensor([snr_db], device=z.device, dtype=z.dtype)
        elif isinstance(snr_db, th.Tensor) and snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0)
        snr_linear = 10.0 ** (snr_db / 10.0)
        signal_power = z.pow(2).mean()
        noise_power = signal_power / (snr_linear + 1e-8)
        while noise_power.dim() < z.dim():
            noise_power = noise_power.unsqueeze(-1)
        noise = th.randn_like(z) * th.sqrt(noise_power)
        return z + noise


# ================================================================
#  Complete SwinJSCC Codec
# ================================================================

class SwinJSCC(nn.Module):
    """Complete codec: encoder + AWGN channel + decoder.

    Accepts and returns [B, C, H, W] latents, preserving 2D spatial structure.
    Compatible with VAE latent [B, 4, 32, 32].
    """

    def __init__(self, in_channels=4, channel_uses=128, embed_dim=96,
                 depths=(2, 2), num_heads=(4, 6), window_size=(8, 8), mlp_ratio=4.0,
                 latent_spatial=32):
        super().__init__()
        self.encoder = SwinJSCCEncoder(
            in_channels, channel_uses, embed_dim, depths, num_heads, window_size, mlp_ratio,
            latent_spatial)
        self.channel = AWGNChannel()
        self.decoder = SwinJSCCDecoder(
            in_channels, channel_uses, embed_dim, depths, num_heads, window_size, mlp_ratio,
            latent_spatial)
        self.channel_uses = channel_uses
        self.latent_spatial = latent_spatial


    def forward(self, z, snr_db, snr_rx=None):
        """Full pipeline: encode latent -> channel transmit -> decode latent.

        Args:
            z:      [B, C, H, W] clean latent (e.g., VAE latent [B, 4, 32, 32])
            snr_db: scalar or [B] per-sample channel SNR in dB
            snr_rx: optional receiver-side SNR estimate. When given, the noise
                    is drawn at the true snr_db but the decoder's SNR embedding
                    sees snr_rx, i.e. the receiver is fed an estimate that
                    differs from the channel. Used by the SNR-mismatch sweep;
                    None reproduces the ideal-estimate path exactly.

        Returns:
            z_hat:  [B, C, H, W] channel-corrupted latent
        """
        z_sym = self.encoder(z, snr_db)
        z_sym_hat = self.channel(z_sym, snr_db)
        z_hat = self.decoder(z_sym_hat, snr_db if snr_rx is None else snr_rx)
        return z_hat

    def get_bandwidth_ratio(self):
        return self.channel_uses / (self.encoder.in_channels * self.encoder.grid_h * self.encoder.grid_w)


# ================================================================
#  Test
# ================================================================

if __name__ == "__main__":
    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"Testing SwinJSCC with VAE latent [B,4,32,32] on {device}...")

    codec = SwinJSCC(
        in_channels=4, channel_uses=128,
        embed_dim=96, depths=(2, 2), num_heads=(4, 6),
        window_size=(8, 8), mlp_ratio=4.0,
    ).to(device)

    n_params = sum(p.numel() for p in codec.parameters())
    print(f"  Params: {n_params:,}")

    # Test with VAE latent shape
    z = th.randn(4, 4, 32, 32, device=device)
    for snr in [-10, 0, 10, 20]:
        z_hat = codec(z, snr_db=snr)
        mse = (z - z_hat).pow(2).mean().item()
        print(f"  SNR={snr:+3d} dB: MSE={mse:.5f}, shape={z_hat.shape}")
        assert z_hat.shape == (4, 4, 32, 32), f"Shape mismatch: {z_hat.shape}"

    bw = codec.get_bandwidth_ratio()
    print(f"  Bandwidth ratio: {bw:.4f}")

    print(f"\n[PASS] SwinJSCC with 2D latent OK")

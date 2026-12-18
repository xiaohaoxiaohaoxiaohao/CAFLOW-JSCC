"""
FiLM-Conditioned Diffusion UNet for LDSC.

Adapted from GESCO's SPADE-conditioned UNet, modified to accept a compact
512-dim CLIP semantic token instead of 2D segmentation maps.

Key change: replaces SPADE (Spatially-Adaptive Normalization) with FiLM
(Feature-wise Linear Modulation) driven by the CLIP semantic token.
The 512-dim token is projected to match timestep embedding dimensions
and injected as an auxiliary conditioning signal throughout the network.

Architecture layout:
  Encoder (down):  ResBlock (time only)  ×N per level  [NO semantic cond]
  Bottleneck:      FiLMResBlock (time + semantic token)
  Decoder (up):    FiLMResBlock (time + semantic token)  ×N per level
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import math
from abc import abstractmethod

import torch as th
import torch.nn as nn
import torch.nn.functional as F

from nn_utils import (
    SiLU,
    conv_nd,
    linear,
    avg_pool_nd,
    zero_module,
    normalization,
    timestep_embedding,
    checkpoint,
)


# ============================================================
#  Building blocks
# ============================================================

class TimestepBlock(nn.Module):
    @abstractmethod
    def forward(self, x, emb):
        """x: [B, C, ...], emb: [B, emb_dim]"""


class FiLMTimestepBlock(nn.Module):
    """Block that takes both timestep embedding and semantic conditioning."""
    @abstractmethod
    def forward(self, x, emb, sem_emb):
        """x: [B, C, ...], emb: [B, emb_dim], sem_emb: [B, sem_dim]"""


class TimestepEmbedSequential(nn.Sequential, TimestepBlock, FiLMTimestepBlock):
    def forward(self, x, emb, sem_emb=None):
        for layer in self:
            if isinstance(layer, FiLMTimestepBlock):
                x = layer(x, emb, sem_emb)
            elif isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        if use_conv:
            self.conv = conv_nd(dims, channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        stride = 2 if dims != 3 else (1, 2, 2)
        if use_conv:
            self.op = conv_nd(dims, channels, self.out_channels, 3, stride=stride, padding=1)
        else:
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        return self.op(x)


# ============================================================
#  ResBlock (encoder — timestep only, no semantic conditioning)
# ============================================================

class ResBlock(TimestepBlock):
    def __init__(self, channels, emb_channels, dropout, out_channels=None,
                 use_conv=False, use_scale_shift_norm=False, dims=2,
                 use_checkpoint=False, up=False, down=False):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            SiLU(),
            linear(emb_channels, 2 * self.out_channels if use_scale_shift_norm
                   else self.out_channels),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            SiLU(),
            nn.Dropout(p=dropout),
            zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)),
        )

        self.skip_connection = (
            nn.Identity() if self.out_channels == channels
            else conv_nd(dims, channels, self.out_channels, 3, padding=1) if use_conv
            else conv_nd(dims, channels, self.out_channels, 1)
        )

    def forward(self, x, emb):
        return checkpoint(self._forward, (x, emb), self.parameters(), self.use_checkpoint)

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)

        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        return self.skip_connection(x) + h


# ============================================================
#  FiLMResBlock (decoder + bottleneck — semantic conditioning)
# ============================================================

class FiLMResBlock(FiLMTimestepBlock):
    """ResBlock with FiLM conditioning from 512-dim CLIP semantic token.

    The semantic token is projected to produce per-channel scale/bias
    that modulates the normalized features, adapting the generation
    to the intended semantic content.
    """

    def __init__(self, channels, emb_channels, sem_dim, dropout,
                 out_channels=None, use_conv=False, use_scale_shift_norm=False,
                 dims=2, use_checkpoint=False, up=False, down=False):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_norm = nn.GroupNorm(32, channels, affine=True)
        self.in_layers = nn.Sequential(
            SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down
        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        # Timestep embedding projection
        self.emb_layers = nn.Sequential(
            SiLU(),
            linear(emb_channels, 2 * self.out_channels if use_scale_shift_norm
                   else self.out_channels),
        )

        # Semantic token -> FiLM parameters (for input + output stages)
        self.sem_proj = nn.Sequential(
            nn.Linear(sem_dim, 256),
            SiLU(),
            nn.Linear(256, self.channels * 2 + self.out_channels * 2),
        )

        self.out_norm = nn.GroupNorm(32, self.out_channels, affine=True)
        self.out_layers = nn.Sequential(
            SiLU(),
            nn.Dropout(p=dropout),
            zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)),
        )

        self.skip_connection = (
            nn.Identity() if self.out_channels == channels
            else conv_nd(dims, channels, self.out_channels, 3, padding=1) if use_conv
            else conv_nd(dims, channels, self.out_channels, 1)
        )

    def forward(self, x, emb, sem_emb):
        return checkpoint(self._forward, (x, emb, sem_emb),
                          self.parameters(), self.use_checkpoint)

    def _forward(self, x, emb, sem_emb):
        # FiLM modulation from semantic token
        # sem_proj outputs: in_scale | in_shift | out_scale | out_shift
        sem_params = self.sem_proj(sem_emb)
        in_scale, in_shift, out_scale, out_shift = sem_params.split(
            [self.channels, self.channels, self.out_channels, self.out_channels], dim=1
        )
        while len(in_scale.shape) < len(x.shape):
            in_scale = in_scale[..., None, None]
            in_shift = in_shift[..., None, None]
            out_scale = out_scale[..., None, None]
            out_shift = out_shift[..., None, None]

        # Input: normalize -> FiLM modulate -> conv
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = self.in_norm(x)
            h = h * (1 + in_scale) + in_shift
            h = in_rest(h)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_norm(x)
            h = h * (1 + in_scale) + in_shift
            h = self.in_layers(h)

        # Timestep conditioning
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]

        # Output: timestep modulate -> norm -> FiLM modulate -> conv
        if self.use_scale_shift_norm:
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = self.out_norm(h) * (1 + scale) + shift
        else:
            h = h + emb_out

        h = h * (1 + out_scale) + out_shift
        h = self.out_layers(h)
        return self.skip_connection(x) + h


# ============================================================
#  AttentionBlock
# ============================================================

class AttentionBlock(nn.Module):
    def __init__(self, channels, num_heads=1, num_head_channels=-1,
                 use_checkpoint=False, use_new_attention_order=False):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        self.attention = QKVAttention(self.num_heads)
        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        return checkpoint(self._forward, (x,), self.parameters(), True)

    def _forward(self, x):
        b, c, *spatial = x.shape
        x = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x))
        h = self.attention(qkv)
        h = self.proj_out(h)
        return (x + h).reshape(b, c, *spatial)


class QKVAttention(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.n_heads = n_heads

    def forward(self, qkv):
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum("bct,bcs->bts",
                           (q * scale).view(bs * self.n_heads, ch, length),
                           (k * scale).view(bs * self.n_heads, ch, length))
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight,
                      v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)


# ============================================================
#  Semantic Projection (512-dim token → FiLM conditioning)
# ============================================================

class SemanticProjection(nn.Module):
    """Projects CLIP 512-dim token to a semantic embedding used for FiLM.

    The projection is shared across all FiLMResBlocks; each block has its
    own `sem_proj` to produce channel-specific scale/bias.
    """

    def __init__(self, sem_dim: int = 512, time_embed_dim: int = 512):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(sem_dim, time_embed_dim),
            SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
            SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )

    def forward(self, s: th.Tensor) -> th.Tensor:
        return self.proj(s)  # [B, time_embed_dim]


# ============================================================
#  Full UNet Model
# ============================================================

class FiLMUNetModel(nn.Module):
    """UNet with FiLM semantic conditioning for LDSC.

    Encoder: standard ResBlocks (timestep only) — no semantic injection
    Bottleneck + Decoder: FiLMResBlocks — semantic token modulates features

    Args:
        image_size:       input image resolution (assumed square)
        in_channels:      input channels (3 for RGB)
        model_channels:   base channel count
        out_channels:     output channels (3 or 6)
        num_res_blocks:   residual blocks per level
        attention_resolutions: resolutions at which to apply self-attention
        channel_mult:     channel multiplier per level
        sem_dim:          CLIP semantic token dimension (512)
        dropout:          dropout rate
        use_scale_shift_norm: FiLM-like timestep conditioning
        resblock_updown:  use ResBlocks for up/down sampling
    """

    def __init__(self, image_size, in_channels, model_channels, out_channels,
                 num_res_blocks, attention_resolutions, channel_mult=(1, 2, 4, 8),
                 sem_dim=512, dropout=0.0, use_scale_shift_norm=True,
                 conv_resample=True, dims=2, use_checkpoint=False,
                 num_heads=1, num_head_channels=-1, num_heads_upsample=-1,
                 resblock_updown=True, use_new_attention_order=False,
                 snr_cond=False, num_res_blocks_enc=None):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.use_checkpoint = use_checkpoint
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.snr_cond = snr_cond

        # Per-level encoder block count (if None, use num_res_blocks uniformly)
        if num_res_blocks_enc is None:
            num_res_blocks_enc = [num_res_blocks] * len(channel_mult)

        # Time embedding
        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        # SNR embedding (optional: channel SNR conditioning, SNR-LDM inspired)
        if snr_cond:
            self.snr_embed = nn.Sequential(
                linear(model_channels, time_embed_dim),
                SiLU(),
                linear(time_embed_dim, time_embed_dim),
            )
        else:
            self.snr_embed = None

        # Semantic token projection (shared)
        self.semantic_proj = SemanticProjection(sem_dim, time_embed_dim)

        # ---- Encoder (input_blocks) ----
        # Encoder uses standard ResBlocks (NO semantic conditioning)
        ch = input_ch = int(channel_mult[0] * model_channels)
        self.input_blocks = nn.ModuleList([
            TimestepEmbedSequential(conv_nd(dims, in_channels, ch, 3, padding=1))
        ])
        self._feature_size = ch
        input_block_chans = [ch]
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks_enc[level]):
                layers = [
                    ResBlock(ch, time_embed_dim, dropout,
                             out_channels=int(mult * model_channels),
                             dims=dims, use_checkpoint=use_checkpoint,
                             use_scale_shift_norm=use_scale_shift_norm)
                ]
                ch = int(mult * model_channels)
                if ds in attention_resolutions:
                    layers.append(AttentionBlock(
                        ch, use_checkpoint=use_checkpoint,
                        num_heads=num_heads, num_head_channels=num_head_channels,
                        use_new_attention_order=use_new_attention_order))
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = int(channel_mult[level + 1] * model_channels)
                down_layers = [
                    ResBlock(ch, time_embed_dim, dropout,
                             out_channels=out_ch, dims=dims,
                             use_checkpoint=use_checkpoint,
                             use_scale_shift_norm=use_scale_shift_norm,
                             down=True)
                ]
                if ds * 2 in attention_resolutions:
                    down_layers.append(AttentionBlock(
                        out_ch, use_checkpoint=use_checkpoint,
                        num_heads=num_heads, num_head_channels=num_head_channels,
                        use_new_attention_order=use_new_attention_order))
                self.input_blocks.append(TimestepEmbedSequential(*down_layers))
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        # ---- Bottleneck (middle_block) ----
        # Bottleneck uses FiLMResBlocks — semantic conditioning starts here
        self.middle_block = TimestepEmbedSequential(
            FiLMResBlock(ch, time_embed_dim, time_embed_dim, dropout,
                         dims=dims, use_checkpoint=use_checkpoint,
                         use_scale_shift_norm=use_scale_shift_norm),
            AttentionBlock(ch, use_checkpoint=use_checkpoint,
                           num_heads=num_heads, num_head_channels=num_head_channels,
                           use_new_attention_order=use_new_attention_order),
            FiLMResBlock(ch, time_embed_dim, time_embed_dim, dropout,
                         dims=dims, use_checkpoint=use_checkpoint,
                         use_scale_shift_norm=use_scale_shift_norm),
        )
        self._feature_size += ch

        # ---- Decoder (output_blocks) ----
        # Decoder uses FiLMResBlocks — semantic conditioning
        self.output_blocks = nn.ModuleList([])
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    FiLMResBlock(ch + ich, time_embed_dim, time_embed_dim, dropout,
                                 out_channels=int(model_channels * mult),
                                 dims=dims, use_checkpoint=use_checkpoint,
                                 use_scale_shift_norm=use_scale_shift_norm)
                ]
                ch = int(model_channels * mult)
                if ds in attention_resolutions:
                    layers.append(AttentionBlock(
                        ch, use_checkpoint=use_checkpoint,
                        num_heads=num_heads_upsample,
                        num_head_channels=num_head_channels,
                        use_new_attention_order=use_new_attention_order))
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        FiLMResBlock(ch, time_embed_dim, time_embed_dim, dropout,
                                     out_channels=out_ch, dims=dims,
                                     use_checkpoint=use_checkpoint,
                                     use_scale_shift_norm=use_scale_shift_norm,
                                     up=True)
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            SiLU(),
            zero_module(conv_nd(dims, input_ch, out_channels, 3, padding=1)),
        )

    def forward(self, x, timesteps, sem_tokens=None, snr_db=None):
        """Forward pass.

        Args:
            x:          [B, 3, H, W] noisy image
            timesteps:  [B] diffusion timestep
            sem_tokens: [B, 512] CLIP semantic tokens (from receiver)
            snr_db:     scalar or [B] channel SNR in dB (None = no channel cond)

        Returns:
            output: [B, 3, H, W] predicted noise
        """
        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        # Add SNR conditioning to timestep embedding (SNR-LDM inspired)
        if snr_db is not None and self.snr_embed is not None:
            if not isinstance(snr_db, th.Tensor):
                snr_db = th.full((x.shape[0],), snr_db, device=x.device, dtype=th.float)
            elif snr_db.dim() == 0:
                snr_db = snr_db.unsqueeze(0).expand(x.shape[0])
            snr_emb = self.snr_embed(timestep_embedding(snr_db, self.model_channels))
            emb = emb + snr_emb

        # Project semantic token to conditioning embedding
        sem_emb = self.semantic_proj(sem_tokens) if sem_tokens is not None else None

        # Encoder
        h = x
        for module in self.input_blocks:
            h = module(h, emb, sem_emb=None)  # no semantic cond in encoder
            hs.append(h)

        # Bottleneck
        h = self.middle_block(h, emb, sem_emb)

        # Decoder
        for module in self.output_blocks:
            skip = hs.pop()
            # When num_res_blocks_enc != num_res_blocks, a transition block
            # may receive a skip at a different spatial resolution than h.
            # Interpolate the skip to match h before concatenation.
            if skip.shape[-2:] != h.shape[-2:]:
                skip = th.nn.functional.interpolate(
                    skip, size=h.shape[-2:], mode='bilinear', align_corners=False)
            h = th.cat([h, skip], dim=1)
            h = module(h, emb, sem_emb)

        return self.out(h)

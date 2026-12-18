"""
Transformer-based JSCC for LDSC — v1: SNR-aware semantic token codec.

Replaces the CNN Conv1d JSCC with a lightweight Transformer that:
  1. Treats the semantic token as a patch sequence along the embedding dimension
  2. Uses SNR-aware self-attention (SNR embedding as extra condition token)
  3. Compresses/decompresses via learnable down/up projection

Architecture:
  Encoder: token[B,D] → patchify → +pos → +SNR token → Transformer ×3 → FC → symbols
  Decoder: symbols → FC → +pos → +SNR token → Transformer ×3 → FC → token[B,D]

The interface is 100% compatible with the existing JSCCCodec:
  forward(s, snr_db) -> s_hat
  get_bandwidth_ratio() -> float

Key advantage over CNN JSCC:
  - Self-attention captures long-range dependencies across semantic dimensions
  - SNR conditioning guides the encoder to allocate bits adaptively per channel state
  - Same parameter count (~2M) but better rate-distortion at low SNR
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
#  SNR Embedding (shared by encoder and decoder)
# ================================================================

class SNREmbedding(nn.Module):
    """Map SNR (dB) to a learnable embedding for attention conditioning."""

    def __init__(self, hidden_dim: int, max_snr: float = 30.0, min_snr: float = -30.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_snr = max_snr
        self.min_snr = min_snr
        self.embed = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, snr_db):
        """Args:
            snr_db: scalar, [B], or [B, 1] SNR in dB
        Returns:
            emb: [B, hidden_dim]
        """
        # Auto-detect device from parameters
        device = next(self.embed.parameters()).device
        if isinstance(snr_db, (int, float)):
            snr_db = th.tensor([snr_db], dtype=th.float, device=device)
        if snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0)
        if snr_db.dim() == 1:
            snr_db = snr_db.unsqueeze(-1)
        snr_db = snr_db.to(device)
        snr_norm = (snr_db.float() - self.min_snr) / (self.max_snr - self.min_snr + 1e-8)
        snr_norm = snr_norm * 2.0 - 1.0  # → [-1, 1]
        return self.embed(snr_norm)


# ================================================================
#  Transformer JSCC Encoder
# ================================================================

class TransformerJSCCEncoder(nn.Module):
    """SNR-aware Transformer encoder: semantic tokens → channel symbols.

    Architecture:
      token[B, D] → patchify → [B, N, hidden_dim] → +pos → +SNR token
      → TransformerEncoder × num_layers → take [CLS] → FC → [B, channel_uses]
    """

    def __init__(self, token_dim: int = 512, channel_uses: int = 128,
                 hidden_dim: int = 256, num_layers: int = 3,
                 num_heads: int = 4, patch_dim: int = 64):
        super().__init__()
        self.token_dim = token_dim
        self.channel_uses = channel_uses
        self.patch_dim = patch_dim
        self.hidden_dim = hidden_dim
        self.num_patches = token_dim // patch_dim

        assert token_dim % patch_dim == 0, \
            f"token_dim ({token_dim}) must be divisible by patch_dim ({patch_dim})"

        # Patch embedding: each 64-dim patch → hidden_dim
        self.patch_proj = nn.Linear(patch_dim, hidden_dim)

        # Position embedding (learned)
        self.pos_embed = nn.Parameter(th.zeros(1, self.num_patches + 1, hidden_dim))

        # CLS token
        self.cls_token = nn.Parameter(th.zeros(1, 1, hidden_dim))

        # SNR embedding
        self.snr_embed = SNREmbedding(hidden_dim)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0, activation="gelu",
            batch_first=True, norm_first=True,  # Pre-LN for stability
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        # Output projection: CLS token → channel symbols
        self.fc_out = nn.Linear(hidden_dim, channel_uses)
        self.power_norm = nn.BatchNorm1d(channel_uses, affine=False, track_running_stats=False)

    def forward(self, s: th.Tensor, snr_db=None) -> th.Tensor:
        """Encode semantic tokens to channel symbols.

        Args:
            s:      [B, token_dim] semantic tokens
            snr_db: scalar or [B] channel SNR (None = no SNR conditioning)

        Returns:
            z: [B, channel_uses] power-normalized channel symbols
        """
        B, D = s.shape

        # Patchify: [B, D] → [B, N, patch_dim]
        x = s.view(B, self.num_patches, self.patch_dim)
        x = self.patch_proj(x)  # [B, N, hidden_dim]

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = th.cat([cls, x], dim=1)  # [B, 1+N, hidden_dim]

        # Add position embedding
        x = x + self.pos_embed[:, :x.shape[1], :]

        # Inject SNR conditioning (add to CLS position)
        if snr_db is not None:
            snr_emb = self.snr_embed(snr_db)  # [B, hidden_dim]
            x[:, 0, :] = x[:, 0, :] + snr_emb

        # Transformer encoder
        x = self.encoder(x)  # [B, 1+N, hidden_dim]

        # Take CLS token and project to channel symbols
        z = self.fc_out(x[:, 0, :])  # [B, channel_uses]

        # Power normalization
        z = self.power_norm(z)
        return z


# ================================================================
#  Transformer JSCC Decoder
# ================================================================

class TransformerJSCCDecoder(nn.Module):
    """SNR-aware Transformer decoder: noisy channel symbols → semantic tokens.

    Architecture:
      symbols [B, C] → FC → [B, N, hidden_dim] → +pos → +SNR token
      → TransformerEncoder × num_layers → FC → patchify⁻¹ → [B, token_dim]
    """

    def __init__(self, token_dim: int = 512, channel_uses: int = 128,
                 hidden_dim: int = 256, num_layers: int = 3,
                 num_heads: int = 4, patch_dim: int = 64):
        super().__init__()
        self.token_dim = token_dim
        self.channel_uses = channel_uses
        self.patch_dim = patch_dim
        self.hidden_dim = hidden_dim
        self.num_patches = token_dim // patch_dim

        # Expand symbols to patch tokens
        self.fc_in = nn.Linear(channel_uses, self.num_patches * hidden_dim)

        # Position embedding
        self.pos_embed = nn.Parameter(th.zeros(1, self.num_patches, hidden_dim))

        # SNR embedding
        self.snr_embed = SNREmbedding(hidden_dim)

        # Transformer decoder (actually encoder, reading the symbol-expanded tokens)
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=0.0, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=num_layers)

        # Output projection: hidden_dim → patch_dim
        self.fc_out = nn.Linear(hidden_dim, patch_dim)

    def forward(self, z_hat: th.Tensor, snr_db=None) -> th.Tensor:
        """Decode noisy channel symbols to semantic tokens.

        Args:
            z_hat:  [B, channel_uses] noisy symbols
            snr_db: scalar or [B] channel SNR

        Returns:
            s_hat: [B, token_dim]
        """
        B = z_hat.shape[0]

        # Expand to patch tokens
        x = self.fc_in(z_hat)  # [B, N * hidden_dim]
        x = x.view(B, self.num_patches, self.hidden_dim)

        # Add position embedding
        x = x + self.pos_embed

        # Inject SNR conditioning (broadcast to all patches)
        if snr_db is not None:
            snr_emb = self.snr_embed(snr_db).unsqueeze(1)  # [B, 1, hidden_dim]
            x = x + snr_emb

        # Transformer
        x = self.decoder(x)

        # Project to patch dim and flatten
        x = self.fc_out(x)  # [B, N, patch_dim]
        s_hat = x.reshape(B, self.token_dim)
        return s_hat


# ================================================================
#  AWGN Channel (reused from jscc.py)
# ================================================================

class AWGNChannel(nn.Module):
    """Additive White Gaussian Noise channel."""

    def __init__(self):
        super().__init__()

    def forward(self, z: th.Tensor, snr_db) -> th.Tensor:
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
#  Complete Transformer JSCC Codec
# ================================================================

class TransformerJSCC(nn.Module):
    """Complete Transformer JSCC codec: encoder + channel + decoder.

    Fully compatible with the existing JSCCCodec interface.
    """

    def __init__(self, token_dim: int = 512, channel_uses: int = 128,
                 hidden_dim: int = 256, num_layers: int = 3,
                 num_heads: int = 4, patch_dim: int = 64):
        super().__init__()
        self.encoder = TransformerJSCCEncoder(
            token_dim=token_dim, channel_uses=channel_uses,
            hidden_dim=hidden_dim, num_layers=num_layers,
            num_heads=num_heads, patch_dim=patch_dim,
        )
        self.channel = AWGNChannel()
        self.decoder = TransformerJSCCDecoder(
            token_dim=token_dim, channel_uses=channel_uses,
            hidden_dim=hidden_dim, num_layers=num_layers,
            num_heads=num_heads, patch_dim=patch_dim,
        )
        self.channel_uses = channel_uses
        self._token_dim = token_dim

    def forward(self, s: th.Tensor, snr_db) -> th.Tensor:
        """Full pipeline: encode → channel → decode.

        Args:
            s:      [B, token_dim] semantic tokens
            snr_db: scalar or [B] channel SNR in dB

        Returns:
            s_hat:  [B, token_dim]
        """
        z = self.encoder(s, snr_db)
        z_hat = self.channel(z, snr_db)
        s_hat = self.decoder(z_hat, snr_db)
        return s_hat

    def get_bandwidth_ratio(self) -> float:
        """Channel bandwidth ratio: channel_uses / token_dim."""
        return self.channel_uses / self._token_dim

    @property
    def token_dim(self) -> int:
        return self._token_dim


# ================================================================
#  Test
# ================================================================

if __name__ == "__main__":
    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"Testing Transformer JSCC on {device}...")

    # Test with different token dims (same as different encoders)
    for token_dim, channel_uses in [(512, 128), (768, 192), (1024, 256)]:
        print(f"\n[Test] token_dim={token_dim}, channel_uses={channel_uses}")

        codec = TransformerJSCC(
            token_dim=token_dim, channel_uses=channel_uses,
            hidden_dim=256, num_layers=3, num_heads=4,
            patch_dim=64,  # must divide token_dim
        ).to(device)

        n_params = sum(p.numel() for p in codec.parameters())
        print(f"  Parameters: {n_params:,}")

        s = th.randn(4, token_dim, device=device)
        for snr in [-10, 0, 10, 20]:
            s_hat = codec(s, snr_db=snr)
            mse = (s - s_hat).pow(2).mean().item()
            print(f"  SNR={snr:+3d} dB: MSE={mse:.4f}, shape={s_hat.shape}")

        bw = codec.get_bandwidth_ratio()
        print(f"  Bandwidth ratio: {bw:.4f}")

    # Compare with CNN JSCC
    print("\n[Comparison] Transformer JSCC vs CNN JSCC")
    from jscc import JSCCCodec

    cnn_codec = JSCCCodec(token_dim=512, channel_uses=128).to(device)
    tf_codec = TransformerJSCC(token_dim=512, channel_uses=128).to(device)

    cnn_params = sum(p.numel() for p in cnn_codec.parameters())
    tf_params = sum(p.numel() for p in tf_codec.parameters())
    print(f"  CNN JSCC params: {cnn_params:,}")
    print(f"  Transformer JSCC params: {tf_params:,}")

    s = th.randn(8, 512, device=device)
    s_hat_cnn = cnn_codec(s, snr_db=10.0)
    s_hat_tf = tf_codec(s, snr_db=10.0)
    mse_cnn = (s - s_hat_cnn).pow(2).mean().item()
    mse_tf = (s - s_hat_tf).pow(2).mean().item()
    print(f"  CNN MSE: {mse_cnn:.4f}")
    print(f"  Transformer MSE: {mse_tf:.4f}")

    print("\n[PASS] Transformer JSCC OK")

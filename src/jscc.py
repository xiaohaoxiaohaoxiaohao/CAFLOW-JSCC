"""
AWGN Channel and CNN-based Joint Source-Channel Coding (JSCC) for LDSC.

The JSCC codec compresses 512-dim semantic tokens into channel symbols
and recovers them after noisy transmission, replacing GESCO's approach
of adding noise directly to the semantic representation.
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import torch
import torch.nn as nn
import torch.nn.functional as F


class AWGNChannel(nn.Module):
    """Additive White Gaussian Noise channel.

    Simulates complex baseband transmission. The noise variance is
    controlled by the SNR parameter.
    """

    def __init__(self):
        super().__init__()

    def forward(self, z: torch.Tensor, snr_db) -> torch.Tensor:
        """Transmit through AWGN channel.

        Args:
            z:      [B, d_z] channel input
            snr_db: scalar or [B] per-sample SNR in dB

        Returns:
            z_hat: [B, d_z] noisy channel output
        """
        if isinstance(snr_db, (int, float)):
            snr_db = torch.tensor([snr_db], device=z.device, dtype=z.dtype)
        elif isinstance(snr_db, torch.Tensor) and snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0)

        snr_linear = 10.0 ** (snr_db / 10.0)  # [B] or [1]
        signal_power = z.pow(2).mean()
        noise_power = signal_power / (snr_linear + 1e-8)  # [B] or [1]
        while noise_power.dim() < z.dim():
            noise_power = noise_power.unsqueeze(-1)
        noise = torch.randn_like(z) * torch.sqrt(noise_power)
        return z + noise

    def get_noise_std(self, z: torch.Tensor, snr_db) -> torch.Tensor:
        snr_linear = 10.0 ** (snr_db / 10.0)
        signal_power = z.pow(2).mean()
        return torch.sqrt(signal_power / (snr_linear + 1e-8))


class JSCCEncoder(nn.Module):
    """CNN-based JSCC encoder: semantic tokens → channel symbols.

    Maps semantic tokens of arbitrary dimension to channel symbols through
    an internal 512-dim bottleneck + 1D convolutions.
    """

    def __init__(self, token_dim: int = 512, channel_uses: int = 128):
        super().__init__()
        self.token_dim = token_dim
        self.channel_uses = channel_uses  # d_z (real-valued symbols)
        self.internal_dim = 512

        # Project arbitrary token_dim to internal 512-dim bottleneck
        if token_dim != 512:
            self.in_proj = nn.Linear(token_dim, 512)
        else:
            self.in_proj = nn.Identity()

        # Treat 512-dim token as 8 groups of 64 → reshape to (B, 8, 64)
        # Use 1D conv over the group dimension
        hidden = 256
        self.encoder = nn.Sequential(
            # Input: (B, 8, 64) after reshape
            nn.Conv1d(8, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=3, padding=1, stride=2),   # → (B, 32, 32)
            nn.GELU(),
            nn.Conv1d(32, 64, kernel_size=3, padding=1, stride=2),    # → (B, 64, 16)
            nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.GELU(),
        )

        # Compute flattened size and project to channel uses
        self.flat_dim = 128 * 16  # 2048
        self.fc_out = nn.Linear(self.flat_dim, channel_uses)
        self.power_norm = nn.BatchNorm1d(channel_uses, affine=False)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """Encode semantic tokens to channel symbols.

        Args:
            s: [B, token_dim] semantic tokens

        Returns:
            z: [B, channel_uses] power-normalized channel symbols
        """
        B = s.shape[0]
        s = self.in_proj(s)        # token_dim → 512
        x = s.view(B, 8, 64)       # reshape to group structure
        x = self.encoder(x)
        x = x.flatten(1)
        z = self.fc_out(x)
        z = self.power_norm(z)     # unit power per batch
        return z


class JSCCDecoder(nn.Module):
    """CNN-based JSCC decoder: noisy channel symbols → semantic tokens."""

    def __init__(self, token_dim: int = 512, channel_uses: int = 128):
        super().__init__()
        self.token_dim = token_dim
        self.channel_uses = channel_uses
        self.internal_dim = 512

        hidden = 256
        self.fc_in = nn.Linear(channel_uses, 128 * 16)

        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(128, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(64, 32, kernel_size=3, padding=1, stride=2, output_padding=1),
            nn.GELU(),
            nn.ConvTranspose1d(32, 16, kernel_size=3, padding=1, stride=2, output_padding=1),
            nn.GELU(),
            nn.Conv1d(16, 8, kernel_size=3, padding=1),
        )

        # Project internal 512-dim to target token_dim
        if token_dim != 512:
            self.out_proj = nn.Linear(512, token_dim)
        else:
            self.out_proj = nn.Identity()

    def forward(self, z_hat: torch.Tensor) -> torch.Tensor:
        """Decode noisy channel symbols to semantic tokens.

        Args:
            z_hat: [B, channel_uses]

        Returns:
            s_hat: [B, token_dim]
        """
        B = z_hat.shape[0]
        x = self.fc_in(z_hat)
        x = x.view(B, 128, 16)
        x = self.decoder(x)  # (B, 8, 64)
        x = x.flatten(1)
        s_hat = self.out_proj(x)
        return s_hat


class JSCCCodec(nn.Module):
    """Complete JSCC codec: encoder + channel + decoder."""

    def __init__(self, token_dim: int = 512, channel_uses: int = 128):
        super().__init__()
        self.encoder = JSCCEncoder(token_dim, channel_uses)
        self.channel = AWGNChannel()
        self.decoder = JSCCDecoder(token_dim, channel_uses)
        self.channel_uses = channel_uses

    def forward(self, s: torch.Tensor, snr_db) -> torch.Tensor:
        """Full pipeline: encode → channel → decode.

        Args:
            s:      [B, 512]
            snr_db: scalar or [B] per-sample channel SNR in dB

        Returns:
            s_hat:  [B, 512]
        """
        z = self.encoder(s)
        z_hat = self.channel(z, snr_db)
        s_hat = self.decoder(z_hat)
        return s_hat

    def get_bandwidth_ratio(self) -> float:
        """Channel bandwidth ratio: channel_uses / token_dim."""
        return self.channel_uses / self.encoder.token_dim

"""
Channel Models for LDSC Evaluation v2.

Supports:
  - AWGN: h=1, additive noise only
  - Rayleigh: |h| ~ Rayleigh, complex multiplicative fading + AWGN
  - Rician: |h| ~ Rice(K), LOS + scattered + AWGN

All channels accept SNR in dB and return h (fading) + y (received).
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import math
import torch as th
import torch.nn as nn


class AWGNChannel(nn.Module):
    """Additive White Gaussian Noise channel (baseline)."""

    def forward(self, z, snr_db):
        noise = self._generate_noise(z, snr_db)
        return z + noise, th.ones_like(z)

    def _generate_noise(self, z, snr_db):
        if isinstance(snr_db, (int, float)):
            snr_db = th.tensor([snr_db], device=z.device, dtype=z.dtype)
        elif isinstance(snr_db, th.Tensor) and snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0)
        snr_linear = 10.0 ** (snr_db / 10.0)
        signal_power = z.pow(2).mean(dim=-1, keepdim=True)
        noise_power = signal_power / (snr_linear + 1e-8).view(-1, 1)
        noise = th.randn_like(z) * th.sqrt(noise_power)
        return noise


class RayleighChannel(nn.Module):
    """Rayleigh block-fading channel.

    y = h * z + n, where |h| ~ Rayleigh(sigma=1/sqrt(2)).
    Block fading: h is constant per sample (row in batch).
    """

    def __init__(self, sigma_h: float = 1.0):
        super().__init__()
        self.sigma_h = sigma_h

    def forward(self, z, snr_db):
        """z: [B, C], snr_db: [B] or scalar. Returns y, h_abs."""
        B, C = z.shape
        device = z.device

        # Rayleigh fading coefficient (complex)
        h_real = th.randn(B, 1, device=device) * self.sigma_h
        h_imag = th.randn(B, 1, device=device) * self.sigma_h
        h_abs = th.sqrt(h_real ** 2 + h_imag ** 2)  # [B, 1]

        # AWGN noise
        noise = self._generate_noise(z, snr_db)

        # Apply fading: y = h * z + n
        y = h_abs * z + noise
        return y, h_abs

    def _generate_noise(self, z, snr_db):
        if isinstance(snr_db, (int, float)):
            snr_db = th.tensor([snr_db], device=z.device, dtype=z.dtype)
        elif isinstance(snr_db, th.Tensor) and snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0)
        snr_linear = 10.0 ** (snr_db / 10.0)
        signal_power = z.pow(2).mean(dim=-1, keepdim=True)
        noise_power = signal_power / (snr_linear + 1e-8).view(-1, 1)
        noise = th.randn_like(z) * th.sqrt(noise_power)
        return noise


class RicianChannel(nn.Module):
    """Rician block-fading channel.

    y = h * z + n, with Rician K-factor controlling LOS vs scattered ratio.
    h ~ Rice(K): mean = sqrt(K/(K+1)), var = 1/(K+1).
    """

    def __init__(self, K_factor: float = 3.0):
        """
        Args:
            K_factor: Rician K-factor (default 3.0 = moderate LOS).
                      0 = Rayleigh, >10 = near-AWGN.
        """
        super().__init__()
        self.K = K_factor

    def forward(self, z, snr_db):
        """z: [B, C], snr_db: [B] or scalar. Returns y, h_abs."""
        B, C = z.shape
        device = z.device

        # Rician fading coefficient
        los_power = self.K / (self.K + 1.0)
        nlos_power = 1.0 / (self.K + 1.0)

        # Deterministic LOS component
        h_los = math.sqrt(los_power)

        # Random scattered component
        h_scat_real = th.randn(B, 1, device=device) * math.sqrt(nlos_power)
        h_scat_imag = th.randn(B, 1, device=device) * math.sqrt(nlos_power)
        h_scat_abs = th.sqrt(h_scat_real ** 2 + h_scat_imag ** 2)

        # Combined: |h|
        h_abs = th.sqrt(h_los ** 2 + h_scat_abs ** 2)

        # AWGN noise
        noise = self._generate_noise(z, snr_db)

        # Apply fading
        y = h_abs * z + noise
        return y, h_abs

    def _generate_noise(self, z, snr_db):
        if isinstance(snr_db, (int, float)):
            snr_db = th.tensor([snr_db], device=z.device, dtype=z.dtype)
        elif isinstance(snr_db, th.Tensor) and snr_db.dim() == 0:
            snr_db = snr_db.unsqueeze(0)
        snr_linear = 10.0 ** (snr_db / 10.0)
        signal_power = z.pow(2).mean(dim=-1, keepdim=True)
        noise_power = signal_power / (snr_linear + 1e-8).view(-1, 1)
        noise = th.randn_like(z) * th.sqrt(noise_power)
        return noise


def create_channel(channel_type: str = "awgn", **kwargs):
    """Factory function for channel models."""
    if channel_type.lower() == "awgn":
        return AWGNChannel()
    elif channel_type.lower() == "rayleigh":
        sigma = kwargs.get("sigma_h", 1.0)
        return RayleighChannel(sigma_h=sigma)
    elif channel_type.lower() == "rician":
        K = kwargs.get("K_factor", 3.0)
        return RicianChannel(K_factor=K)
    else:
        raise ValueError(f"Unknown channel type: {channel_type}")


# ================================================================
#  Test
# ================================================================
if __name__ == "__main__":
    device = "cuda" if th.cuda.is_available() else "cpu"
    print(f"Testing channel models on {device}...")

    z = th.randn(8, 128, device=device)
    snr = th.tensor([10.0], device=device)

    for name, ch in [("AWGN", AWGNChannel()),
                     ("Rayleigh", RayleighChannel()),
                     ("Rician K=1", RicianChannel(K_factor=1.0)),
                     ("Rician K=10", RicianChannel(K_factor=10.0))]:
        y, h = ch(z, snr)
        print(f"  {name:<15} |h|_mean={h.mean():.4f}  MSE={((y-z)*h).pow(2).mean():.5f}")

    print("[PASS] Channel models OK")

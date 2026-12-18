"""
Shared model definitions for LDSC Plan A.
Contains AutoEncoder, Encoder, Decoder classes (no training code).
"""

import os as _os
ROOT = _os.environ.get('LDSC_ROOT') or _os.path.dirname(
    _os.path.dirname(_os.path.abspath(__file__)))
DATA = _os.environ.get('LDSC_DATA') or _os.path.join(
    _os.path.dirname(ROOT), 'data')
import torch
import torch.nn as nn
import torch.nn.functional as F


class Encoder(nn.Module):
    """256×256×3 → 32×32×4 latent."""
    def __init__(self, latent_channels=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.SiLU(),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.SiLU(),
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.BatchNorm2d(512), nn.SiLU(),
            nn.Conv2d(512, latent_channels * 2, 3, stride=1, padding=1),
        )

    def forward(self, x):
        return self.net(x)

    def reparameterize(self, mu_logvar):
        mu, logvar = mu_logvar.chunk(2, dim=1)
        std = torch.exp(0.5 * logvar.clamp(-4, 4))
        eps = torch.randn_like(std)
        return mu + eps * std, mu, logvar


class Decoder(nn.Module):
    """32×32×4 latent → 256×256×3 image."""
    def __init__(self, latent_channels=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 512, 3, stride=1, padding=1),
            nn.BatchNorm2d(512), nn.SiLU(),
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256), nn.SiLU(),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.SiLU(),
            nn.ConvTranspose2d(128, 3, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z)


class AutoEncoder(nn.Module):
    def __init__(self, latent_channels=4):
        super().__init__()
        self.encoder = Encoder(latent_channels)
        self.decoder = Decoder(latent_channels)
        self.latent_channels = latent_channels

    def forward(self, x):
        mu_logvar = self.encoder(x)
        z, mu, logvar = self.encoder.reparameterize(mu_logvar)
        x_recon = self.decoder(z)
        return x_recon, mu, logvar, z

    def encode(self, x):
        mu_logvar = self.encoder(x)
        mu = mu_logvar[:, :self.latent_channels]
        return mu

    def decode(self, z):
        return self.decoder(z)

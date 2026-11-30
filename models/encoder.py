from __future__ import annotations

import torch
import torch.nn as nn


class ConvVAEEncoder(nn.Module):
    """Convolutional VAE encoder producing a Gaussian latent distribution."""

    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(inplace=True),
        )
        self.projection = nn.Sequential(nn.Flatten(), nn.Linear(256 * 4 * 4, 256))
        self.mu = nn.Linear(256, latent_dim)
        self.logvar = nn.Linear(256, latent_dim)

    def encode(self, x):
        hidden = self.projection(self.features(x))
        return self.mu(hidden), self.logvar(hidden)

    @staticmethod
    def reparameterize(mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x, sample: bool = True):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar) if sample else mu
        return z, mu, logvar


# Keep the original import name available while making its VAE behavior
# explicit for existing world-model code.
ConvEncoder = ConvVAEEncoder

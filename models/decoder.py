from __future__ import annotations

import torch.nn as nn


class ConvDecoder(nn.Module):
    def __init__(self, latent_dim: int = 64, output_activation: str = "linear"):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(latent_dim, 256 * 4 * 4), nn.ReLU(inplace=True))
        self.network = nn.Sequential(
            nn.Unflatten(1, (256, 4, 4)),
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
        )
        if output_activation == "sigmoid":
            self.output_activation = nn.Sigmoid()
        elif output_activation == "linear":
            self.output_activation = nn.Identity()
        else:
            raise ValueError(f"unsupported output_activation: {output_activation}")

    def forward(self, z):
        return self.output_activation(self.network(self.project(z)))

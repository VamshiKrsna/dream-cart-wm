from __future__ import annotations

import torch
import torch.nn as nn


class LatentDynamics(nn.Module):
    def __init__(self, latent_dim: int = 64, action_dim: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.network = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z, action):
        action_one_hot = torch.nn.functional.one_hot(action.long(), self.action_dim).float()
        return self.network(torch.cat([z, action_one_hot], dim=-1))

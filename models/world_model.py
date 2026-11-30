from __future__ import annotations

import torch.nn as nn

from .decoder import ConvDecoder
from .dynamics import LatentDynamics
from .encoder import ConvEncoder


class DreamCartWorldModel(nn.Module):
    def __init__(self, latent_dim: int = 64, action_dim: int = 2):
        super().__init__()
        self.encoder = ConvEncoder(latent_dim)
        self.decoder = ConvDecoder(latent_dim)
        self.dynamics = LatentDynamics(latent_dim, action_dim)

    def reconstruct(self, frame):
        z, _, _ = self.encoder(frame, sample=False)
        return self.decoder(z)

    def predict_next_latent(self, frame, action):
        z, _, _ = self.encoder(frame, sample=False)
        return self.dynamics(z, action)

    def imagine_next_frame(self, frame, action):
        return self.decoder(self.predict_next_latent(frame, action))

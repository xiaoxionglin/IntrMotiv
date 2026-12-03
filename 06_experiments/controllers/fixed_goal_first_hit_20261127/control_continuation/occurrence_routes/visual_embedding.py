"""Small reward-free visual bottleneck with optional inverse dynamics."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class VisualEmbedding(nn.Module):
    def __init__(self, input_size=192, latent_size=64):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_size, latent_size), nn.Tanh())
        self.decoder = nn.Linear(latent_size, input_size)
        self.inverse = nn.Sequential(nn.Linear(3 * latent_size, latent_size), nn.ReLU(), nn.Linear(latent_size, 5))

    def embed(self, feature):
        return self.encoder(feature)

    def actions(self, current, successor):
        a, b = self.embed(current), self.embed(successor)
        return self.inverse(torch.cat((a, b, b - a), dim=-1))

    def losses(self, current, successor, action):
        a, b = self.embed(current), self.embed(successor)
        reconstruction = (F.mse_loss(self.decoder(a), current) +
                          F.mse_loss(self.decoder(b), successor)) / 2
        inverse = F.cross_entropy(self.inverse(torch.cat((a, b, b - a), dim=-1)), action)
        return reconstruction, inverse / math.log(5)


def projection(training, seed=20261203, width=192):
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((training.shape[1], width), dtype=np.float32) / np.sqrt(width)
    matrix = matrix.astype(np.float32)
    feature = training @ matrix
    center = feature.mean(axis=0)
    scale = np.maximum(feature.std(axis=0), 1e-6)
    return matrix, center, scale


def fit(current, successor, actions, *, auxiliary=False, seed=20261203, epochs=20):
    torch.manual_seed(seed)
    model = VisualEmbedding(current.shape[1])
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    a, b = [torch.as_tensor(x, dtype=torch.float32) for x in (current, successor)]
    chosen = torch.as_tensor(actions, dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    stats = []
    for _ in range(epochs):
        aggregate = np.zeros(2)
        for indices in torch.randperm(len(a), generator=generator).split(256):
            recon, inverse = model.losses(a[indices], b[indices], chosen[indices])
            loss = recon + inverse if auxiliary else recon
            optim.zero_grad()
            loss.backward()
            optim.step()
            aggregate += np.array([recon.item(), inverse.item()]) * len(indices)
        stats.append((aggregate / len(a)).tolist())
    return model.eval(), stats

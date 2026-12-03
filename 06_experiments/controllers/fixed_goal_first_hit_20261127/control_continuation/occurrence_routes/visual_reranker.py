"""Use archive poses to train a small visual candidate reranker."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def pair_features(query, references, cosine):
    discrepancy = np.abs(query[:, None] - references)
    return np.concatenate((cosine[..., None], discrepancy), axis=-1)


def fit(features, labels, *, epochs=20, seed=20261203):
    """Train two linear pair scores with matched targets and no held-out labels."""
    torch.manual_seed(seed)
    features = torch.as_tensor(features, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    scorer = nn.Linear(features.shape[-1], labels.shape[-1])
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=.003)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for batch in torch.randperm(len(features), generator=generator).split(512):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(scorer(features[batch]), labels[batch])
            loss.backward()
            optimizer.step()
    return scorer.weight.detach().numpy(), scorer.bias.detach().numpy()

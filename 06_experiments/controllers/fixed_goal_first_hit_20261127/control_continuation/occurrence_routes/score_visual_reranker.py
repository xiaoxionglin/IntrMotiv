"""Fit the visual reranker across start blocks and audit unseen goal views."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from pose_belief import PoseBelief, normalized_rows
from pose_support import pose_key
from score import tapes
from visual_embedding import projection
from visual_reranker import fit, pair_features


def pairs(tape, localizer, reference, transform, *, excluded=None, stride=1):
    matrix, center, scale = transform
    observation = tape["projection_input"][:-1:stride]
    query = (normalized_rows(observation.astype(np.float32)) @ matrix - center) / scale
    xy = tape["position"][:-1:stride, :2]
    yaw = tape["rotation"][:-1:stride, 1]
    for start in range(0, len(query), 32):
        batch = slice(start, start + 32)
        neighbors, cosine = localizer.visual_neighbors(observation[batch], excluded=excluded)
        keys = localizer.keys[localizer.view_nodes[neighbors]]
        distance = np.linalg.norm(keys[:, :, :2] * 100 - xy[batch, None], axis=2)
        heading = np.abs((keys[:, :, 2] * 15 - yaw[batch, None] + 180) % 360 - 180)
        labels = np.stack((distance <= 200, (distance <= 100) & (heading <= 20)), axis=-1)
        yield pair_features(query[batch], reference[neighbors], cosine), labels


def run(root, weights):
    data = list(tapes(root))
    train = [(block, tape) for block, tape in data if block < 44]
    localizer = PoseBelief((tape for _, tape in train), pose_key)
    train_blocks = np.concatenate([np.full(len(tape["actions"]), block) for block, tape in train])
    transform = projection(localizer.views)
    matrix, center, scale = transform
    reference = (localizer.views @ matrix - center) / scale
    samples = [batch for block, tape in train for batch in
               pairs(tape, localizer, reference, transform, excluded=train_blocks == block, stride=4)]
    x = np.concatenate([features.reshape(-1, features.shape[-1]) for features, _ in samples])
    y = np.concatenate([labels.reshape(-1, 2) for _, labels in samples])
    weight, bias = fit(x, y)
    del x, y, samples
    np.savez(weights, projection=matrix, center=center, scale=scale, weight=weight, bias=bias)

    results = []
    for block, tape in data:
        if block < 44:
            continue
        rows = np.zeros((2, 4), dtype=int)
        for features, labels in pairs(tape, localizer, reference, transform):
            ranking = features @ weight.T + bias
            for task in range(2):
                bank = labels[:, :, task]
                chosen = ranking[:, :, task].argmax(axis=1)
                rows[task] += [len(bank), bank[:, 0].sum(), bank[np.arange(len(bank)), chosen].sum(),
                               bank.any(axis=1).sum()]
        results.append(dict(block=block, results={
            name: dict(zip(("queries", "nearest", "reranked", "support"), counts.tolist(), strict=True))
            for name, counts in zip(("goal", "pose"), rows, strict=True)
        }))
    return dict(weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), rows=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run(args.archive, args.weights), indent=2))

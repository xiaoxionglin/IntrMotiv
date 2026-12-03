"""Measure physical occurrence retrieval from the archived pre-DG visual input."""
import argparse
from itertools import zip_longest
import json
from pathlib import Path

import numpy as np

from score import entry_indices, scaled, tapes


def collect(primary, captured):
    pool = []
    for (block, a), (other_block, b) in zip_longest(tapes(primary), tapes(captured)):
        assert block == other_block
        for key in ("actions", "key", "winner", "sensor", "logits", "position", "rotation"):
            assert np.array_equal(a[key], b[key]), f"Replay differs from primary tape for {key}"
        projection = b["projection_input"]
        assert projection.ndim == 2 and projection.shape[0] == len(a["winner"])
        assert np.isfinite(projection).all()
        entry = entry_indices(a["winner"])
        pool.append(dict(seed=np.full(len(entry), block), winner=a["winner"][entry],
                         pose=a["position"][entry, :2], sensor=a["sensor"][entry],
                         logits=a["logits"][entry], projection=projection[entry].astype(np.float32)))
    return {key: np.concatenate([p[key] for p in pool]) for key in pool[0]}


def nearest(reference, query, *, cosine=False):
    """Use a matrix product and retain the first index at exact distance ties."""
    if cosine:
        nr = np.linalg.norm(reference, axis=1, keepdims=True)
        nq = np.linalg.norm(query, axis=1, keepdims=True)
        reference = reference / np.maximum(nr, 1e-12)
        query = query / np.maximum(nq, 1e-12)
        return (query @ reference.T).argmax(axis=1)
    reference_norms = np.einsum("ij,ij->i", reference, reference)
    # Query norms add the same constant for every candidate in one row.
    return (reference_norms[None] - 2 * (query @ reference.T)).argmin(axis=1)


def score(data):
    results = []
    for g in range(16):
        mask = data["winner"] == g
        row = dict(goal=g, queries=int(mask.sum()), supported=0, within_100={}, within_200={})
        for block in range(32, 48):
            ref = np.flatnonzero(mask & (data["seed"] != block))
            query = np.flatnonzero(mask & (data["seed"] == block))
            if not len(ref) or not len(query):
                continue
            row["supported"] += len(query)
            r, q = data["pose"][ref], data["pose"][query]
            all_distances = np.linalg.norm(q[:, None] - r[None], axis=-1)
            sensor, logits = [scaled(data[k], ref, query) for k in ("sensor", "logits")]
            baseline = [np.column_stack((sensor[i], logits[i])) for i in range(2)]
            project = data["projection"]
            indices = dict(bypass_and_logits=nearest(*baseline),
                           projection_cosine=nearest(project[ref], project[query], cosine=True),
                           projection_standardized=nearest(*scaled(project, ref, query)))
            distances = {name: np.linalg.norm(q - r[idx], axis=1) for name, idx in indices.items()}
            distances["position"] = all_distances.min(axis=1)
            for radius in (100, 200):
                counts = row[f"within_{radius}"]
                for name, values in distances.items():
                    counts[name] = counts.get(name, 0) + int(np.count_nonzero(values <= radius))
        results.append(row)
    return dict(feature_width=int(data["projection"].shape[1]), by_goal=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("captured", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(collect(args.primary, args.captured)), indent=2))

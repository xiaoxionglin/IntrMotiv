"""Hold out full reset seeds when testing history as an occurrence address."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from archived_rectified import signed_uniform_tapes
from score import entry_indices, scaled

LAGS = np.array([1, 2, 4, 8, 16])
RADII = (100, 200)


def observation_windows(scores, actions, entries):
    """Provide only observations through the current step and actions already taken."""
    if len(actions) + 1 < len(scores) or np.any((actions < 0) | (actions >= 5)):
        raise ValueError("Invalid observed action history")
    if np.any(entries < LAGS.max()):
        raise ValueError("Entries must have a complete history window")
    history = scores[entries[:, None] - LAGS].reshape(len(entries), LAGS.size * scores.shape[1])
    motors = np.eye(5)[actions[entries[:, None] - LAGS]].reshape(len(entries), LAGS.size * 5)
    return dict(current=scores[entries], history=history, motor=motors)


def collect(root, manifest):
    tapes = []
    for seed, packet in signed_uniform_tapes(root, manifest):
        scores = packet["scores"]
        winners = np.where(scores.max(axis=1) > 0, scores.argmax(axis=1), 16)
        entries = entry_indices(winners)
        entries = entries[entries >= LAGS.max()]
        tapes.append(dict(seed=np.full(len(entries), seed), winner=winners[entries],
                          position=packet["position"][entries, :2],
                          **observation_windows(scores, packet["actions"], entries)))
    return {k: np.concatenate([tape[k] for tape in tapes]) for k in tapes[0]}


def score(data):
    rows = []
    for g in range(16):
        mask = data["winner"] == g
        row = dict(goal=g, queries=int(mask.sum()), supported=0, counts={r: {} for r in RADII})
        for seed in range(16):
            ref = np.flatnonzero(mask & (data["seed"] != seed))
            query = np.flatnonzero(mask & (data["seed"] == seed))
            if not len(ref) or not len(query):
                continue
            row["supported"] += len(query)
            groups = {k: scaled(data[k], ref, query) for k in ("current", "history", "motor")}
            reference, position = data["position"][ref], data["position"][query]
            all_distances = np.linalg.norm(reference[None] - position[:, None], axis=2)
            result = dict(position=all_distances.min(axis=1))
            for name, keys in (("current", ("current",)), ("DG_history", ("current", "history")),
                               ("DG_and_motor_history", ("current", "history", "motor"))):
                x, y = [np.column_stack([groups[k][i] for k in keys]) for i in range(2)]
                neighbors = cKDTree(x).query(y)[1]
                result[name] = np.linalg.norm(reference[neighbors] - position, axis=1)
            for radius, counts in row["counts"].items():
                for name, values in result.items():
                    counts[name] = counts.get(name, 0) + int(np.count_nonzero(values <= radius))
                counts["identity"] = counts.get("identity", 0) + float((all_distances <= radius).mean(axis=1).sum())
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uniform_root", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                          history_lags=LAGS.tolist(),
                          by_goal=score(collect(args.uniform_root, args.manifest))), indent=2))

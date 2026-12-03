"""Audit pre-DG occurrence labels on the same recorded successors."""
import argparse
import json
from pathlib import Path

import numpy as np

from label_audit import score_labels
from score import tapes


def lookup(data, target):
    """Recover the chosen exploration exemplar without matching live poses."""
    same = data["block"] == target["reference_block"]
    for field in ("sensor", "logits"):
        same &= np.all(data[field] == target[field], axis=1)
    same &= np.all(data["position"][:, :2] == target["position"], axis=1)
    return int(np.flatnonzero(same)[0])


def normalized(features):
    return features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)


def run(capture, panel):
    arrays = []
    for block, tape in tapes(capture):
        n = len(tape["actions"])
        rows = {name: tape[name][1:] for name in ("projection_input", "winner", "sensor", "logits", "position")}
        arrays.append(dict(block=np.full(n, block), terminal=np.arange(n) == n - 1, **rows))
    data = {field: np.concatenate([a[field] for a in arrays]) for field in arrays[0]}
    descriptor = normalized(data.pop("projection_input").astype(np.float32))

    def cosine_distance(targets):
        rows = [lookup(data, t) for t in targets]
        return 1 - descriptor @ descriptor[rows].T

    return score_labels(data, panel, cosine_distance)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.capture, json.loads(args.panel.read_text())), indent=2))

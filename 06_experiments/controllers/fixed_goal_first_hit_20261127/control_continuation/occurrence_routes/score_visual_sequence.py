"""Evaluate same-place view correspondence with held-out start blocks."""
import argparse
import json
from pathlib import Path

import numpy as np

from score import tapes
from visual_sequence import SequenceIndex


def close(query_xy, query_yaw, reference_xy, reference_yaw):
    dist = np.linalg.norm(query_xy[:, None] - reference_xy, axis=-1)
    yaw = np.abs((query_yaw[:, None] - reference_yaw + 180) % 360 - 180)
    return (dist <= 100) & (yaw <= 20)


def run(root):
    data = list(tapes(root))
    training = [tape for block, tape in data if block < 44]
    index = SequenceIndex(training)
    xy = np.concatenate([t["position"][:, :2] for t in training])
    yaw = np.concatenate([t["rotation"][:, 1] for t in training])
    results = []
    for block, tape in data:
        if block < 44:
            continue
        selected = index.match(tape["projection_input"], tape["actions"])
        qxy = tape["position"][index.history:, :2]
        qyaw = tape["rotation"][index.history:, 1]
        top = selected.pop("candidate")
        any_close = close(qxy, qyaw, xy[top], yaw[top]).any(axis=1)
        row = dict(block=block, queries=len(qxy), candidate_close=int(any_close.sum()), close={})
        for name, best in selected.items():
            row["close"][name] = int(close(qxy, qyaw, xy[best, None], yaw[best, None]).sum())
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.bank), indent=2))

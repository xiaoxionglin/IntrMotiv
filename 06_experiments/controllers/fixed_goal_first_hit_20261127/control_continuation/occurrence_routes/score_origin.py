"""Audit whether the route library recognizes the same starting pose in another tape."""
import argparse
import json
from pathlib import Path

import numpy as np

from bank import Transform
from score import tapes

DISTANCE_LIMIT = 100
YAW_LIMIT = 20


def compatible(query_position, query_yaw, reference_position, reference_yaw):
    distance = np.linalg.norm(query_position[:, None] - reference_position[None], axis=-1)
    yaw_delta = np.abs((query_yaw[:, None] - reference_yaw[None] + 180) % 360 - 180)
    return (distance <= DISTANCE_LIMIT) & (yaw_delta <= YAW_LIMIT)


def collect(root):
    records = []
    for block, tape in tapes(root):
        n = len(tape["actions"])
        state = tape["state"][:-1].astype(np.int64)
        # Match the group passed to the actual route library when previous
        # action and state are available, with -1 for a tape's first origin.
        contextual = np.full(n, -1, dtype=np.int64)
        contextual[1:] = (289 * state[1:] + state[:-1]) * 5 + tape["actions"][:-1]
        records.append(dict(
            block=np.full(n, block), query=np.arange(n) % 4 == 0,
            state=state, context=contextual, pose=tape["position"][:-1, :2],
            yaw=tape["rotation"][:-1, 1], sensor=tape["sensor"][:-1],
            visual=tape["projection_input"][:-1].astype(np.float32),
        ))
    return {key: np.concatenate([r[key] for r in records]) for key in records[0]}


def counts(ranked, truth):
    ordered = np.take_along_axis(truth, ranked, axis=1)
    return np.count_nonzero(ordered[:, 0]), np.count_nonzero(ordered[:, :32].any(axis=1))


def rank_l2(q, r):
    # The query norm is constant within each reference comparison.
    squared = np.einsum("ij,ij->i", r, r)[None] - 2 * (q @ r.T)
    return np.argsort(squared, axis=1, kind="stable")


def score(d):
    norms = np.linalg.norm(d["visual"], axis=1, keepdims=True)
    view = d["visual"] / np.maximum(norms, 1e-12)
    report = []
    for block in range(32, 48):
        train = d["block"] != block
        query = ~train & d["query"]
        sensor = Transform.fit(d["sensor"][train]).apply(d["sensor"])
        for group in ("state", "context"):
            total = dict(block=block, group=group, queries=int(query.sum()), supported=0, oracle=0,
                         bypass_first=0, visual_first=0, bypass_top32=0, visual_top32=0)
            for key in np.unique(d[group][query]):
                if key < 0:
                    continue
                q = np.flatnonzero(query & (d[group] == key))
                r = np.flatnonzero(train & (d[group] == key))
                if not len(r):
                    continue
                truth = compatible(d["pose"][q], d["yaw"][q], d["pose"][r], d["yaw"][r])
                total["supported"] += len(q)
                total["oracle"] += int(truth.any(axis=1).sum())
                for name, ranked in (
                    ("bypass", rank_l2(sensor[q], sensor[r])),
                    ("visual", np.argsort(-(view[q] @ view[r].T), axis=1, kind="stable")),
                ):
                    first, top = counts(ranked, truth)
                    total[f"{name}_first"] += int(first)
                    total[f"{name}_top32"] += int(top)
            report.append(total)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(collect(args.bank)), indent=2))

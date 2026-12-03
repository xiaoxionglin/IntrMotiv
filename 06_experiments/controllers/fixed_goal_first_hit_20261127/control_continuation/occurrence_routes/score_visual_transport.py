"""Audit graph-stitch witnesses using only recorded views and actions to match."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_belief import normalized_rows
from score import tapes
from score_visual_sequence import close
from visual_transport import witness_scores

HORIZON = 4
NEIGHBORS = 32


def pack(training):
    ref = []
    offset = 0
    for tape in training:
        length = len(tape["projection_input"])
        ref.extend(offset + np.arange(length - HORIZON))
        offset += length
    return (np.asarray(ref), normalized_rows(np.concatenate(
        [p["projection_input"] for p in training]).astype(np.float32)),
        np.concatenate([np.r_[p["actions"], -1] for p in training]),
        np.concatenate([p["position"][:, :2] for p in training]),
        np.concatenate([p["rotation"][:, 1] for p in training]))


def run(root):
    data = list(tapes(root))
    references, views, actions, xy, yaw = pack([tape for block, tape in data if block < 44])
    indexed = views[references]
    results = []
    for block, tape in data:
        if block < 44:
            continue
        visual = normalized_rows(tape["projection_input"].astype(np.float32))
        count = len(visual) - HORIZON
        modes = {m: dict(accepted=0, close=0) for m in ("view", "word_1", "word_2", "word_4")}
        for i in range(0, count, 32):
            rows = np.arange(i, min(i + 32, count))
            scores = visual[rows] @ indexed.T
            near = np.argpartition(-scores, NEIGHBORS - 1, axis=1)[:, :NEIGHBORS]
            first_score = np.take_along_axis(scores, near, axis=1)
            candidates = references[near]
            future, agree = [], []
            for lag in range(1, HORIZON + 1):
                future.append(np.einsum("nd,nkd->nk", visual[rows + lag], views[candidates + lag]))
                agree.append(tape["actions"][rows + lag - 1, None] == actions[candidates + lag - 1])
            future, agree = np.stack(future, axis=-1), np.stack(agree, axis=-1)
            truth = close(tape["position"][rows, :2], tape["rotation"][rows, 1], xy[candidates], yaw[candidates])
            ranks = dict(view=first_score, **{
                f"word_{length}": witness_scores(first_score, future, agree, length) for length in (1, 2, 4)
            })
            for mode, value in ranks.items():
                col = value.argmax(axis=1)
                accepted = np.isfinite(value[np.arange(len(rows)), col])
                modes[mode]["accepted"] += int(accepted.sum())
                modes[mode]["close"] += int((accepted & truth[np.arange(len(rows)), col]).sum())
        results.append(dict(block=block, queries=count, modes=modes))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.bank), indent=2))

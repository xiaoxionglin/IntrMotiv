"""Score target occupancy estimates on held-out reward-free tapes."""
import argparse
import json
from pathlib import Path

import numpy as np

from arrival_observer import ArrivalObserver
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes


def metrics(truth, predicted):
    truth, predicted = truth.ravel(), np.asarray(predicted, dtype=np.float64).ravel()
    positives = int(np.count_nonzero(truth))
    order = np.argsort(-predicted, kind="stable")
    ordered = predicted[order]
    last = np.r_[ordered[:-1] != ordered[1:], True]
    true_total = np.cumsum(truth[order])[last]
    selected = (np.flatnonzero(last) + 1)
    average_precision = None
    if positives:
        average_precision = float(((true_total / selected) * np.diff(np.r_[0, true_total])).sum() / positives)
    decisions = {}
    for confidence in (.1, .5, .9):
        called = predicted >= confidence
        decisions[str(confidence)] = dict(calls=int(called.sum()), true=int(np.count_nonzero(called & truth)))
    return dict(queries=len(truth), positives=positives, average_precision=average_precision,
                brier=float(np.square(predicted - truth).mean()), confidence=decisions)


def audit(root, points):
    data = list(tapes(root))
    training = [tape for block, tape in data if block < 44]
    graph = PoseModel(training)
    localizer = PoseBelief(training, pose_key)
    assert graph.index == localizer.index
    observer = ArrivalObserver(graph, training, points)
    truth, by_mode, by_block = [], {m: [] for m in ("center", "state", "joint")}, {}
    for block, tape in data:
        if block < 44:
            continue
        query = tape["projection_input"][:-1]
        nodes = np.concatenate([localizer.visual_candidates(query[i:i + 32])
                                for i in range(0, len(query), 32)])
        realized = np.linalg.norm(tape["position"][:-1, None, :2] - points[None], axis=-1) <= 200
        predictions = {m: [] for m in by_mode}
        previous = None
        for t, candidates in enumerate(nodes):
            emission = localizer.likelihood(candidates)
            action = int(tape["actions"][t - 1]) if t else None
            previous, *estimators = observer.predict(localizer, emission, previous, action)
            for m, estimate in zip(predictions, estimators, strict=True):
                predictions[m].append(estimate)
        truth.append(realized)
        for mode, scores in predictions.items():
            by_mode[mode].append(scores)
        by_block.setdefault(block, []).append((realized, predictions))
    pooled = {m: metrics(np.concatenate(truth), np.concatenate(s)) for m, s in by_mode.items()}
    blocks = {b: {m: metrics(np.concatenate([t for t, _ in rows]),
                              np.concatenate([p[m] for _, p in rows])) for m in by_mode}
              for b, rows in by_block.items()}
    return dict(pooled=pooled, by_block=blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    goals = json.loads(args.panel.read_text())
    points = np.asarray([target["position"] for entry in goals for target in entry["targets"]])
    print(json.dumps(audit(args.archive, points), indent=2))

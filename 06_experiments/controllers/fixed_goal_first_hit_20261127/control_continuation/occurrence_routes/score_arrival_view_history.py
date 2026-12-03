"""Audit direct view votes and calibrated causal history on held-out starts."""
import argparse
import json
from pathlib import Path

import numpy as np

from arrival_view_history import ArrivalReadout, history_features, votes
from pose_belief import PoseBelief
from pose_support import pose_key
from score import tapes
from score_arrival_observer import metrics


def membership(tape, centers):
    return np.linalg.norm(tape["position"][:-1, None, :2] - centers[None], axis=-1) <= 200


def make_examples(bank, data, centers, *, training):
    labels = np.concatenate([membership(tape, centers) for b, tape in data if b < 44])
    start_blocks = np.concatenate([np.full(len(tape["actions"]), block)
                                   for block, tape in data if block < 44])
    result = []
    for block, tape in data:
        if (block < 44) != training:
            continue
        query = tape["projection_input"][:-1]
        exclude = start_blocks == block if training else None
        candidates = np.concatenate([bank.visual_neighbors(query[i:i + 32], excluded=exclude)[0]
                                     for i in range(0, len(query), 32)])
        result.append((block, votes(candidates, labels), membership(tape, centers)))
    return result


def audit(source, centers):
    data = list(tapes(source))
    bank = PoseBelief((t for b, t in data if b < 44), pose_key)
    fit = make_examples(bank, data, centers, training=True)
    test = make_examples(bank, data, centers, training=False)
    readouts = {}
    for context in (1, 4):
        x = np.concatenate([history_features(v, context) for _, v, _ in fit])
        y = np.concatenate([label for _, _, label in fit])
        readouts[context] = ArrivalReadout(x, y)
    reports = {}
    for block in sorted({b for b, _, _ in test}):
        rows = [(v, y) for b, v, y in test if b == block]
        truth = np.concatenate([y for _, y in rows])
        predictions = {"vote": np.concatenate([v for v, _ in rows])}
        for context, model in readouts.items():
            features = np.concatenate([history_features(v, context) for v, _ in rows])
            predictions[f"history{context}"] = model.predict(features)
        reports[block] = truth, predictions
    pooled = {name: metrics(np.concatenate([y for y, _ in reports.values()]),
                             np.concatenate([p[name] for _, p in reports.values()]))
              for name in next(iter(reports.values()))[1]}
    by_block = {block: {name: metrics(truth, values) for name, values in predictions.items()}
                for block, (truth, predictions) in reports.items()}
    return dict(pooled=pooled, by_block=by_block,
                parameters={context: model.parameters() for context, model in readouts.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    goals = json.loads(args.panel.read_text())
    points = np.asarray([target["position"] for entry in goals for target in entry["targets"]])
    print(json.dumps(audit(args.archive, points), indent=2))

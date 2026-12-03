"""Measure exact and spatial localization after adding missing heading states."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from heading_backoff import HeadingBackoff
from heading_belief import HeadingBelief
from pose_belief import PoseBelief
from pose_support import pose_key
from score import tapes


def audit(root):
    data = list(tapes(root))
    training = [tape for block, tape in data if block < 44]
    base = PoseBelief(training, pose_key)
    extended = HeadingBelief(base, HeadingBackoff(training))
    models = {"original": base, "expanded": extended}
    reports = {}
    for block, tape in data:
        if block < 44:
            continue
        query = tape["projection_input"][:-1]
        nodes = np.concatenate([base.visual_candidates(query[i:i + 32])
                                for i in range(0, len(query), 32)])
        positions = tape["position"][:-1, :2]
        yaw = tape["rotation"][:-1, 1]
        truths = pose_key(positions, yaw, 100)
        previous = dict.fromkeys(models)
        for t, (key, candidates) in enumerate(zip(truths, nodes, strict=True)):
            group = "original" if key in base.index else "added" if key in extended.index else "absent"
            entries = reports.setdefault(block, {}).setdefault(group, {})
            for name, model in models.items():
                emission = model.likelihood(candidates)
                action = int(tape["actions"][t - 1]) if t else None
                belief = previous[name] = model.update(emission, previous[name], action)
                estimate = model.keys[belief.argmax()]
                truth = model.index.get(key)
                distance = np.linalg.norm(estimate[:2] * 100 - positions[t])
                error_yaw = abs((estimate[2] * 15 - yaw[t] + 180) % 360 - 180)
                out = entries.setdefault(name, Counter())
                out["queries"] += 1
                out["exact"] += int(tuple(estimate) == key)
                out["near"] += int(distance <= 100 and error_yaw <= 20)
                out["truth_mass"] += float(belief[truth]) if truth is not None else 0
                out["visual_supported"] += int(truth is not None and emission[truth] > 0)
    return dict(observed_nodes=len(base.index), expanded_nodes=len(extended.index), blocks=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2))

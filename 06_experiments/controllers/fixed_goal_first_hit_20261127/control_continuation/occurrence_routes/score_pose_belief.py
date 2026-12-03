"""Score visual localization on complete held-out native reward-free tapes."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_belief import PoseBelief
from pose_support import pose_key
from score import tapes


def evaluate(model, tape):
    query = tape["projection_input"][:-1]
    actions = tape["actions"]
    nodes = np.concatenate([model.visual_candidates(query[i:i + 32]) for i in range(0, len(query), 32)])
    origin = tape["position"][:-1, :2]
    yaw = tape["rotation"][:-1, 1]
    query_keys = pose_key(origin, yaw, 100)
    previous = None
    outputs = dict(queries=len(query), true_bin_supported=0, visual_exact=0, filtered_exact=0,
                   visual_close=0, filtered_close=0, visually_supported_exact=0)
    for t, candidates in enumerate(nodes):
        emission = model.likelihood(candidates)
        previous = model.update(emission, previous, int(actions[t - 1]) if t else None)
        truth = model.index.get(query_keys[t])
        if truth is not None:
            outputs["true_bin_supported"] += 1
            outputs["visually_supported_exact"] += int(emission[truth] > 0)
        for label, node in (("visual", emission.argmax()), ("filtered", previous.argmax())):
            outputs[f"{label}_exact"] += int(node == truth)
            estimate = model.keys[node]
            distance = np.linalg.norm(estimate[:2] * 100 - origin[t])
            delta_yaw = abs((estimate[2] * 15 - yaw[t] + 180) % 360 - 180)
            outputs[f"{label}_close"] += int(distance <= 100 and delta_yaw <= 20)
    return outputs


def run(root):
    data = list(tapes(root))
    model = PoseBelief((t for b, t in data if b < 44), pose_key)
    return [dict(block=block, **evaluate(model, tape)) for block, tape in data if block >= 44]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.bank), indent=2))

"""Evaluate bounded landmark bridge action predictions on held-out uniform logs."""
import argparse
import json
from pathlib import Path

import numpy as np

from bridge_actions import ACTIONS, BridgeActions, key
from landmark_bridge import LandmarkBridge
from pose_support import pose_key
from score import tapes
from score_landmark_bridge import registrations


class LandmarkActions(BridgeActions):
    def __init__(self, packets, starts, anchors, discount=None):
        super().__init__(packets)
        edges = []
        for tape in packets:
            keys = pose_key(tape["position"], tape["rotation"][:, 1], 100)
            edges.extend(zip(keys, keys[1:]))
        self.bridge = LandmarkBridge(list(self.bridge.index), edges, starts, anchors, discount=discount)

    def gain(self, u, v):
        return self.bridge.gain(u, v)


def run(root, discount=None):
    data = list(tapes(root))
    training = [t for block, t in data if block < 44]
    global_policy = BridgeActions(training)
    policy = LandmarkActions(training, *registrations(root), discount=discount)
    rows = []
    for block in range(44, 48):
        for tape_index, tape in enumerate(t for b, t in data if b == block):
            if tape_index % 2:
                continue
            actions = tape["actions"]
            rng = np.random.default_rng(140003 + 100 * block + tape_index)
            assert np.array_equal(actions, rng.integers(ACTIONS, size=len(actions)))
            poses = np.column_stack((tape["position"][:, :2], tape["rotation"][:, 1]))
            states = key(poses)
            totals = {m: dict(weight=0., weighted_gain=0., weighted_positive=0.)
                      for m in ("uniform", "least_count", "global_bridge", "landmark_bridge")}
            for i, action in enumerate(actions):
                gain = policy.gain(states[i], states[i + 1])
                probabilities = policy.policies(poses[i])
                probabilities["landmark_bridge"] = probabilities.pop("bridge")
                probabilities["global_bridge"] = global_policy.policies(poses[i])["bridge"]
                for mode, prob in probabilities.items():
                    weight = ACTIONS * prob[action]
                    totals[mode]["weight"] += float(weight)
                    totals[mode]["weighted_gain"] += float(weight * gain)
                    totals[mode]["weighted_positive"] += float(weight * (gain > 0))
            rows.append(dict(block=block, tape=tape_index, decisions=len(actions), outcomes=totals))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--discount", type=float)
    args = parser.parse_args()
    print(json.dumps(run(args.bank, args.discount), indent=2))

"""Logged uniform-action evaluation of a fixed predicted bridge acquisition rule."""
import argparse
import json
from pathlib import Path

import numpy as np

from bridge_actions import ACTIONS, BridgeActions, key
from score import tapes


def run(root):
    data = list(tapes(root))
    model = BridgeActions([t for block, t in data if block < 44])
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
            stats = {m: dict(weight=0., weighted_bridge_gain=0., weighted_positive_edges=0.)
                     for m in ("uniform", "least_count", "bridge")}
            supported = 0
            for i, action in enumerate(actions):
                gain = model.gain(states[i], states[i + 1])
                supported += int(states[i] in model.bridge.index)
                for mode, p in model.policies(poses[i]).items():
                    weight = ACTIONS * p[action]
                    stats[mode]["weight"] += float(weight)
                    stats[mode]["weighted_bridge_gain"] += float(weight * gain)
                    stats[mode]["weighted_positive_edges"] += float(weight * (gain > 0))
            rows.append(dict(block=block, tape=tape_index, decisions=len(actions),
                             supported=supported, stats=stats))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.bank), indent=2))

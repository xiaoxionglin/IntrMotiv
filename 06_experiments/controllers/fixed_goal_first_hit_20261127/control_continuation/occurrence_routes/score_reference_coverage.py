"""Compare evenly spread and concentrated visual memories at the same size."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_belief import PoseBelief
from pose_support import pose_key
from score import tapes


def memory_sets(reference):
    def rows(blocks):
        return np.flatnonzero(np.isin(reference, blocks))

    count = 4 * 4 * 256
    arms = {f"compact_{block}": rows(range(block, block + 4)) for block in (32, 36, 40)}
    arms["spread"] = np.linspace(0, len(reference) - 1, count, dtype=int)
    arms["full"] = np.arange(len(reference))
    assert all(len(indices) == count for name, indices in arms.items() if name != "full")
    assert len(np.unique(arms["spread"])) == count
    assert len(np.unique(reference[arms["spread"]])) == 12
    return arms


def run(root):
    data = list(tapes(root))
    train = [(block, tape) for block, tape in data if block < 44]
    original = PoseBelief((tape for _, tape in train), pose_key)
    blocks = np.concatenate([np.full(len(tape["actions"]), block) for block, tape in train])
    subset = memory_sets(blocks)
    masks = {name: ~np.isin(np.arange(len(blocks)), indices) for name, indices in subset.items()}
    results = []
    for block, tape in data:
        if block < 44:
            continue
        x = tape["projection_input"][:-1]
        xy, yaw = tape["position"][:-1, :2], tape["rotation"][:-1, 1]
        counts = {}
        for name, mask in masks.items():
            references = np.concatenate([original.visual_neighbors(x[i:i + 32], excluded=mask)[0]
                                         for i in range(0, len(x), 32)])
            keys = original.keys[original.view_nodes[references]]
            dist = np.linalg.norm(keys[:, :, :2] * 100 - xy[:, None], axis=2)
            heading = np.abs((keys[:, :, 2] * 15 - yaw[:, None] + 180) % 360 - 180)
            goal = dist <= 200
            pose = (dist <= 100) & (heading <= 20)
            counts[name] = dict(goal_first=int(goal[:, 0].sum()), goal_support=int(goal.any(axis=1).sum()),
                                pose_first=int(pose[:, 0].sum()), pose_support=int(pose.any(axis=1).sum()))
        results.append(dict(block=block, queries=len(x), results=counts))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2))

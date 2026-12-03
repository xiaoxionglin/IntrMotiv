"""Audit hierarchical pose transitions on complete held-out start blocks."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from nested_pose import NestedPose, fine_key
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes


def run(root, panel):
    data = list(tapes(root))
    train = [tape for block, tape in data if block < 44]
    coarse, fine, backed = PoseModel(train), NestedPose(train, backoff=False), NestedPose(train)
    assert fine.index == backed.index
    counts = Counter(zip(fine.rows, fine.successors, strict=True))
    parents = Counter(zip(fine.parent_rows, fine.successors, strict=True))
    commands = []
    for item in panel:
        targets = np.asarray([target["position"] for target in item["targets"]])
        for choice in (0, 1):
            paths = [model.solve(targets, choice)[0][-1] >= 0 for model in (coarse, fine, backed)]
            assert not (paths[1] & ~paths[2]).any()
            commands.append((targets, paths))

    results = []
    for block, tape in data:
        if block < 44:
            continue
        x = tape["position"][:, :2]
        yaw = tape["rotation"][:, 1]
        node = np.asarray([fine.index.get(k, -1) for k in fine_key(x, yaw)])
        coarse_node = np.asarray([coarse.index.get(k, -1) for k in pose_key(x, yaw, 100)])
        row = dict(block=block, decisions=len(tape["actions"]), fine_origin=0, fine_action=0, fine_successor=0,
                   backoff_action=0, backoff_successor=0, backoff_mass=0.,
                   eligible=0, coarse_path=0, fine_path=0, backed_path=0)
        for source, dest, action in zip(node[:-1], node[1:], tape["actions"], strict=True):
            if source < 0:
                continue
            row["fine_origin"] += 1
            address = source * fine.actions + action
            if fine.counts[address]:
                row["fine_action"] += 1
                row["fine_successor"] += counts[address, dest] > 0
                continue
            parent = fine.parent_of[source] * fine.actions + action
            if fine.parent_counts[parent]:
                row["backoff_action"] += 1
                row["backoff_successor"] += parents[parent, dest] > 0
                row["backoff_mass"] += parents[parent, dest] / fine.parent_counts[parent]
        for targets, paths in commands:
            outside = (np.linalg.norm(x[:-1, None] - targets[None], axis=-1) > 200).all(axis=1)
            row["eligible"] += int(outside.sum())
            for name, states, supported in zip(("coarse", "fine", "backed"),
                                                (coarse_node, node, node), paths, strict=True):
                row[f"{name}_path"] += int((outside & (states[:-1] >= 0) & supported[states[:-1]]).sum())
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    panel = json.loads((args.archive / "physical_panel.json").read_text())
    print(json.dumps(run(args.archive, panel), indent=2))

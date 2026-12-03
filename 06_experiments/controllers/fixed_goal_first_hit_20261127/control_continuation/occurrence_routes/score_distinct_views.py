"""Audit pose coverage and action decisions after deduplicating visual neighbors."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_belief import PoseBelief
from pose_support import pose_key
from score import tapes
from score_belief_actions import score


def run(root, panel, fallback):
    data = list(tapes(root))
    train = [tape for block, tape in data if block < 44]
    retrieval = []
    for mode in ("original", "distinct"):
        localizer = PoseBelief(train, pose_key, distinct=mode == "distinct")
        for block, tape in data:
            if block < 44:
                continue
            x = tape["projection_input"][:-1]
            nodes = np.concatenate([localizer.visual_candidates(x[start:start + 32])
                                    for start in range(0, len(x), 32)])
            candidate = localizer.keys[nodes]
            xy, yaw = tape["position"][:-1, :2], tape["rotation"][:-1, 1]
            dist = np.linalg.norm(candidate[:, :, :2] * 100 - xy[:, None], axis=2)
            delta_yaw = np.abs((candidate[:, :, 2] * 15 - yaw[:, None] + 180) % 360 - 180)
            exact = np.asarray([localizer.index.get(key, -1) for key in pose_key(xy, yaw, 100)])
            near = (dist <= 100) & (delta_yaw <= 20)
            retrieval.append(dict(mode=mode, block=block, queries=len(x),
                                  distinct_nodes=sum(len(np.unique(row)) for row in nodes),
                                  first_near=int(near[:, 0].sum()), near_support=int(near.any(axis=1).sum()),
                                  exact_support=int((nodes == exact[:, None]).any(axis=1).sum())))
    options = {"distinct": {"distinct": True}}
    return dict(retrieval=retrieval,
                actions=score(data, panel, fallback, {"original": data, "distinct": data}, options))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("fallback", type=Path)
    args = parser.parse_args()
    with np.load(args.fallback) as fit:
        weights = fit["planned_action"]
    print(json.dumps(run(args.archive, json.loads(args.panel.read_text()), weights), indent=2))

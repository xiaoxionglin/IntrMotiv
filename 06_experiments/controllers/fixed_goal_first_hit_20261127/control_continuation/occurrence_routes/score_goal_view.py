"""Ground held-out goal views with the reward-free graph and score their physical locations."""
import argparse
import json
from pathlib import Path

import numpy as np

from goal_view import GoalView
from pose_belief import PoseBelief
from pose_support import pose_key
from score import tapes


def run(root):
    data = list(tapes(root))
    localizer = PoseBelief((tape for block, tape in data if block < 44), pose_key)
    grounder = GoalView(localizer)
    results = []
    for block, tape in data:
        if block < 44:
            continue
        x = tape["projection_input"][:-1]
        nodes = np.concatenate([localizer.visual_candidates(x[i:i + 32])
                                for i in range(0, len(x), 32)])
        centers = grounder.center_index[nodes]
        nearest = centers[:, 0]
        pooled = np.asarray([grounder.center(n) for n in nodes])
        truth = tape["position"][:-1, :2]
        nearest_error = np.linalg.norm(grounder.centers[nearest] - truth, axis=1)
        pooled_error = np.linalg.norm(grounder.centers[pooled] - truth, axis=1)
        in_support = (np.linalg.norm(grounder.centers[centers] - truth[:, None], axis=2) <= 200).any(axis=1)
        interpolated = (pooled[:, None] != centers).all(axis=1)
        for winner in np.unique(tape["winner"][:-1]):
            mask = tape["winner"][:-1] == winner
            results.append(dict(
                block=block, winner=int(winner), queries=int(mask.sum()),
                reference_within_200=int((mask & in_support).sum()),
                nearest_within_100=int((mask & (nearest_error <= 100)).sum()),
                pooled_within_100=int((mask & (pooled_error <= 100)).sum()),
                nearest_within_200=int((mask & (nearest_error <= 200)).sum()),
                pooled_within_200=int((mask & (pooled_error <= 200)).sum()),
                changed=int((mask & (pooled != nearest)).sum()),
                off_shortlist=int((mask & interpolated).sum()),
                off_shortlist_within_200=int((mask & interpolated & (pooled_error <= 200)).sum()),
            ))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2))

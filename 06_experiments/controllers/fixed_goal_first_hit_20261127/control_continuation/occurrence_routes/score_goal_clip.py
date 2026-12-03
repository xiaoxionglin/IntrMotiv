"""Ground held-out goal clips and score only the addressed frame."""
import argparse
import json
from pathlib import Path

import numpy as np

from goal_clip import clip_beliefs
from pose_belief import PoseBelief
from pose_support import pose_key
from score import tapes


def run(root, half_width=4):
    data = list(tapes(root))
    localizer = PoseBelief((tape for block, tape in data if block < 44), pose_key, reverse=True)
    centers = localizer.keys[:, :2] * 100
    results = []
    for block, tape in data:
        if block < 44:
            continue
        x = tape["projection_input"]
        nodes = np.concatenate([localizer.visual_candidates(x[i:i + 32])
                                for i in range(0, len(x), 32)])
        emissions = np.asarray([localizer.likelihood(n) for n in nodes])
        indices = np.arange(half_width, len(x) - half_width)
        clips = []
        for i in indices:
            start, end = i - half_width, i + half_width
            beliefs = clip_beliefs(localizer, emissions[start:end + 1], tape["actions"][start:end],
                                   center=half_width)
            clips.append([b.argmax() for b in beliefs])
        estimates = np.column_stack((nodes[indices, 0], np.asarray(clips)))
        truth = tape["position"][indices, :2]
        error = np.linalg.norm(centers[estimates] - truth[:, None], axis=2)
        eligible = tape["winner"][indices]
        for winner in np.unique(eligible):
            mask = eligible == winner
            results.append(dict(block=block, winner=int(winner), queries=int(mask.sum()), results={
                mode: dict(within_100=int((error[mask, j] <= 100).sum()),
                           within_200=int((error[mask, j] <= 200).sum()),
                           changed_center=int(np.any(centers[estimates[mask, j]] !=
                                                     centers[estimates[mask, 0]], axis=1).sum()))
                for j, mode in enumerate(("single_view", "past", "future", "both"))
            }))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2))

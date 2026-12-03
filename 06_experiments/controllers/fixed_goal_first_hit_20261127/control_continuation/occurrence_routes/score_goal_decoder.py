"""Fit direct goal-location scores and compare them on held-out views."""
import argparse
import json
from pathlib import Path

import numpy as np

from goal_decoder import goal_labels, ridge
from pose_belief import PoseBelief, normalized_rows
from pose_support import pose_key
from score import tapes
from visual_embedding import projection


def run(root):
    data = list(tapes(root))
    train = [tape for block, tape in data if block < 44]
    localizer = PoseBelief(train, pose_key)
    centers, center_of = np.unique(localizer.keys[:, :2] * 100, axis=0, return_inverse=True)
    matrix, mean, scale = projection(localizer.views)
    x = (localizer.views @ matrix - mean) / scale
    coordinate = np.concatenate([tape["position"][:-1, :2] for tape in train]).astype(np.float32)
    weight, bias = ridge(x, goal_labels(coordinate, centers.astype(np.float32)))
    result = []
    for block, tape in data:
        if block < 44:
            continue
        query = tape["projection_input"][:-1]
        reference = np.concatenate([localizer.visual_candidates(query[i:i + 32])
                                    for i in range(0, len(query), 32)])
        shortlist = center_of[reference]
        x = (normalized_rows(query.astype(np.float32)) @ matrix - mean) / scale
        score = x @ weight + bias
        restricted = np.take_along_axis(score, shortlist, axis=1).argmax(axis=1)
        estimate = dict(nearest=shortlist[:, 0], restricted=shortlist[np.arange(len(query)), restricted],
                        direct=score.argmax(axis=1))
        truth = tape["position"][:-1, :2]
        off_list = (estimate["direct"][:, None] != shortlist).all(axis=1)
        counts = {}
        for mode, choice in estimate.items():
            distance = np.linalg.norm(centers[choice] - truth, axis=1)
            counts[mode] = dict(within_100=int((distance <= 100).sum()),
                                within_200=int((distance <= 200).sum()))
            if mode == "direct":
                counts[mode].update(off_list=int(off_list.sum()),
                                    off_list_correct=int((off_list & (distance <= 200)).sum()))
        result.append(dict(block=block, queries=len(query), results=counts))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2))

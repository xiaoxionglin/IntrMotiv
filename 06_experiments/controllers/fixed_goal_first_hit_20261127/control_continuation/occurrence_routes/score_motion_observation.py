"""Verify realized-motion prediction on held-out reward-free views."""
import argparse
import json
from pathlib import Path

import numpy as np

from bridge_actions import local_motion
from motion_observation import estimates, fit_motion
from pose_belief import normalized_rows
from score import tapes
from visual_embedding import projection


UNITS = np.array([100., 100., 15.], dtype=np.float32)


def samples(packets, transform):
    matrix, mean, scale = transform
    inputs, successors, outcomes, actions = [], [], [], []
    for tape in packets:
        views = normalized_rows(tape["projection_input"].astype(np.float32))
        x = (views @ matrix - mean) / scale
        poses = np.column_stack((tape["position"][:, :2], tape["rotation"][:, 1]))
        inputs.append(x[:-1])
        successors.append(x[1:])
        outcomes.append(local_motion(poses[:-1], poses[1:]) / UNITS)
        actions.append(tape["actions"])
    return tuple(np.concatenate(part) for part in (inputs, successors, outcomes, actions))


def run(root):
    data = list(tapes(root))
    archive = [tape for block, tape in data if block < 44]
    reference = normalized_rows(np.concatenate([tape["projection_input"][:-1] for tape in archive]).astype(np.float32))
    transform = projection(reference)
    model = fit_motion(*samples(archive, transform))
    results = []
    for block, tape in data:
        if block < 44:
            continue
        start, successor, truth, actions = samples([tape], transform)
        predicted = estimates(model, start, successor, actions)
        for action in np.unique(actions):
            use = actions == action
            scores = {}
            for name, value in predicted.items():
                error = (value[use] - truth[use]) * UNITS
                distance = np.linalg.norm(error[:, :2], axis=1)
                yaw = np.abs((error[:, 2] + 180) % 360 - 180)
                scores[name] = dict(translation_error_sum=float(distance.sum()),
                                    yaw_error_sum=float(yaw.sum()),
                                    near=int(((distance <= 50) & (yaw <= 20)).sum()))
            results.append(dict(block=block, action=int(action), queries=int(use.sum()), results=scores))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2))

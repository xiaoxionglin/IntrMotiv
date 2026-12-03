"""Measure model-based action regret of visual beliefs at held-out real poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key, zone
from score import tapes


def observation_beliefs(localizer, tape):
    query = tape["projection_input"][:-1]
    near = np.concatenate([localizer.visual_candidates(query[i:i + 32])
                           for i in range(0, len(query), 32)])
    framewise, filtered = [], []
    previous = None
    for t, nodes in enumerate(near):
        visual = localizer.likelihood(nodes)
        previous = localizer.update(visual, previous, int(tape["actions"][t - 1]) if t else None)
        framewise.append(csr_matrix(visual / visual.sum()))
        filtered.append(csr_matrix(previous))
    from scipy.sparse import vstack

    return vstack(framewise), vstack(filtered)


def metrics(estimate, truth, fallback):
    best = truth.max(axis=1)
    active = best > 0
    selected = estimate.argmax(axis=1)
    needs_fallback = estimate.max(axis=1) <= 0
    selected[needs_fallback] = fallback[needs_fallback]
    value = truth[np.arange(len(truth)), selected]
    chosen = value[active]
    return dict(queries=int(active.sum()), optimal=int(np.isclose(chosen, best[active]).sum()),
                zero_value=int(np.count_nonzero(chosen <= 0)),
                fallback=int((needs_fallback & active).sum()),
                total_regret=float((best[active] - chosen).sum()))


def run(root, panel, fallback):
    data = list(tapes(root))
    reference = [tape for block, tape in data if block < 44]
    control = PoseModel(reference)
    localizer = PoseBelief(reference, pose_key)
    assert control.index == localizer.index
    solutions = {}
    for entry in panel:
        goal, targets = entry["goal"], entry["targets"]
        points = [t["position"] for t in targets]
        for choice in (0, 1):
            _, values = control.solve(points, choice)
            active = zone(control.position, points, 100, choice) == -1
            q = control.action_values(values[-2])
            solutions[goal, choice] = points, q * active[:, None]

    outputs = []
    for block, tape in data:
        if block < 44:
            continue
        visual, filtered = observation_beliefs(localizer, tape)
        pos = tape["position"][:-1, :2]
        yaw = tape["rotation"][:-1, 1]
        known = np.asarray([control.index.get(k, -1) for k in pose_key(pos, yaw, 100)])
        top = np.asarray(visual.argmax(axis=1)).reshape(-1)
        for (goal, choice), (points, q) in solutions.items():
            outside = (np.linalg.norm(pos[:, None] - np.asarray(points)[None], axis=-1) > 200).all(axis=1)
            use = outside & (known >= 0)
            truth = q[known[use]]
            default = fallback[tape["state"][:-1][use], goal]
            estimates = dict(top_visual=q[top[use]], visual_belief=visual[use] @ q,
                             filtered_belief=filtered[use] @ q)
            outputs.append(dict(block=block, goal=goal, choice=choice, results={
                mode: metrics(estimate, truth, default) for mode, estimate in estimates.items()
            }))
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("fallback", type=Path)
    args = parser.parse_args()
    with np.load(args.fallback) as fit:
        weights = fit["planned_action"]
    result = run(args.archive, json.loads(args.panel.read_text()), weights)
    print(json.dumps(result, indent=2))

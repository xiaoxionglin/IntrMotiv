"""Measure model-based action regret of visual beliefs at held-out real poses."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, vstack

from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key, zone
from score import tapes


def observation_beliefs(localizer, tape, *, recovery=False):
    query = tape["projection_input"][:-1]
    near = np.concatenate([localizer.visual_candidates(query[i:i + 32])
                           for i in range(0, len(query), 32)])
    framewise, filtered, compatible = [], [], []
    previous = None
    recovered = None
    for t, nodes in enumerate(near):
        visual = localizer.likelihood(nodes)
        action = int(tape["actions"][t - 1]) if t else None
        previous = localizer.update(visual, previous, action)
        framewise.append(csr_matrix(visual / visual.sum()))
        filtered.append(csr_matrix(previous))
        if recovery:
            recovered = localizer.update_compatible(visual, recovered, action)
            compatible.append(csr_matrix(recovered))
    if recovery:
        return vstack(framewise), vstack(filtered), vstack(compatible)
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


def score(data, panel, fallback, feature_arms=None, localizer_options=None):
    reference = [tape for block, tape in data if block < 44]
    control = PoseModel(reference)
    arms = feature_arms or {"": data}
    options = localizer_options or {}
    localizers = {
        name: PoseBelief([tape for block, tape in packets if block < 44], pose_key,
                         **options.get(name, {}))
        for name, packets in arms.items()
    }
    assert all(control.index == localizer.index for localizer in localizers.values())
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
    for i, (block, tape) in enumerate(data):
        if block < 44:
            continue
        beliefs = {}
        for name, packets in arms.items():
            assert packets[i][0] == block
            visual, filtered = observation_beliefs(localizers[name], packets[i][1])
            top = np.asarray(visual.argmax(axis=1)).reshape(-1)
            beliefs[name] = (visual, filtered, top)
        pos = tape["position"][:-1, :2]
        yaw = tape["rotation"][:-1, 1]
        known = np.asarray([control.index.get(k, -1) for k in pose_key(pos, yaw, 100)])
        for (goal, choice), (points, q) in solutions.items():
            outside = (np.linalg.norm(pos[:, None] - np.asarray(points)[None], axis=-1) > 200).all(axis=1)
            use = outside & (known >= 0)
            truth = q[known[use]]
            default = fallback[tape["state"][:-1][use], goal]
            estimates = {}
            for name, (visual, filtered, top) in beliefs.items():
                prefix = name + "/" if name else ""
                estimates[prefix + "top_visual"] = q[top[use]]
                estimates[prefix + "visual_belief"] = visual[use] @ q
                estimates[prefix + "filtered_belief"] = filtered[use] @ q
            outputs.append(dict(block=block, goal=goal, choice=choice, results={
                mode: metrics(estimate, truth, default) for mode, estimate in estimates.items()
            }))
    return outputs


def run(root, panel, fallback):
    return score(list(tapes(root)), panel, fallback)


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

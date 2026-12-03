"""Audit conditional observations before changing DMLab control."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from arrival_events import ArrivalEvents
from motion_observation import fit_motion
from pose_belief import PoseBelief, normalized_rows, observe_prediction
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes
from score_belief_actions import metrics
from score_endpoint_replay import collection_binding, load_supplements
from score_motion_observation import samples
from score_route_order import digest
from vision_motion_filter import predict_motion_weighted
from visual_embedding import projection


MODES = ("empirical", "mean_motion", "view_motion")


def run(root):
    source = root.parent / "occurrence_projection_20261203_r1"
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    data = list(tapes(source))
    supplements = load_supplements(collection)
    memory = [t for block, t in data if block < 44] + supplements["replay"] + supplements["uniform"]
    reference = normalized_rows(np.concatenate([t["projection_input"][:-1] for t in memory]).astype(np.float32))
    transform = projection(reference)
    x, successor, motion, actions = samples(memory, transform)
    motion_models = fit_motion(x, successor, motion, actions)
    localizer = PoseBelief(memory, pose_key)
    model = PoseModel(memory)
    assert model.index == localizer.index
    assert np.array_equal(model.rows % model.actions, actions)
    empirical = {}
    variances = {}
    for action, (mean, current, _) in motion_models.items():
        use = actions == action
        empirical[action] = model.rows[use] // model.actions, model.successors[use], motion[use]
        correct = x[use] @ current[0] + current[1]
        variances[action] = {
            "mean_motion": np.maximum(((motion[use] - mean) ** 2).mean(axis=0), np.finfo(float).eps),
            "view_motion": np.maximum(((motion[use] - correct) ** 2).mean(axis=0), np.finfo(float).eps),
        }

    event = ArrivalEvents(model, memory)
    plans = []
    for entry in json.loads((root / "physical_panel.json").read_text()):
        goal = entry["goal"]
        points = np.asarray([target["position"] for target in entry["targets"]])
        for choice in (0, 1):
            graph, continuation = event.solve(points, choice, arrival_slack=True)
            plans.append((goal, points, graph.action_values(continuation[-2])[:model.size]))
    with np.load(root.parent / "membership_prospective_all_20261201_r1/corrected.npz") as fit:
        fallback = fit["planned_action"]

    by_block = {}
    for block, tape in data:
        if block < 44:
            continue
        x, _, _, actions = samples([tape], transform)
        nearest = localizer.visual_candidates(tape["projection_input"][:-1])
        beliefs = {mode: [] for mode in MODES}
        for t, nodes in enumerate(nearest):
            emission = localizer.likelihood(nodes)
            if t == 0:
                for history in beliefs.values():
                    history.append(localizer.update(emission))
                continue
            action = int(actions[t - 1])
            ordinary = beliefs["empirical"]
            ordinary.append(localizer.update(emission, ordinary[-1], action))
            mean, current, _ = motion_models[action]
            estimates = {"mean_motion": mean, "view_motion": x[t - 1] @ current[0] + current[1]}
            for mode, predicted in estimates.items():
                history = beliefs[mode]
                prior = predict_motion_weighted(history[-1], *empirical[action], predicted, variances[action][mode])
                history.append(observe_prediction(emission, prior, localizer.recovery))

        xy, yaw = tape["position"][:-1, :2], tape["rotation"][:-1, 1]
        actual = np.asarray([model.index.get(key, -1) for key in pose_key(xy, yaw, 100)])
        known = np.flatnonzero(actual >= 0)
        groups = by_block.setdefault(block, {m: {"localization": Counter(), "control": Counter()} for m in MODES})
        for mode, rows in beliefs.items():
            beliefs_by_step = np.asarray(rows)
            top = beliefs_by_step.argmax(axis=1)
            position = localizer.keys[top]
            distance = np.linalg.norm(position[:, :2] * 100 - xy, axis=1)
            heading = np.abs((position[:, 2] * 15 - yaw + 180) % 360 - 180)
            mass = beliefs_by_step[known, actual[known]]
            counts = groups[mode]
            counts["localization"].update(queries=len(top), known=len(known),
                exact=int(np.count_nonzero(top == actual)),
                nearby=int(np.count_nonzero((distance <= 100) & (heading <= 20))),
                true_mass=float(mass.sum()), positive_true_mass=int(np.count_nonzero(mass > 0)))
            sparse = csr_matrix(beliefs_by_step)
            for goal, target, q in plans:
                outside = (np.linalg.norm(xy[:, None] - target[None], axis=-1) > 200).all(axis=1)
                use = outside & (actual >= 0)
                default = fallback[tape["state"][:-1][use], goal]
                counts["control"].update(metrics(sparse[use] @ q, q[actual[use]], default))
    return dict(source=digest(source / "release.sha256"), collection=collection_binding(collection), by_block=by_block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

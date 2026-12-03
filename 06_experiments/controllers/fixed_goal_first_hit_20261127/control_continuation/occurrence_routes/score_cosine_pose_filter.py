"""Compare hard and calibrated observation support on held-out reward-free tapes."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from arrival_events import ArrivalEvents
from cosine_pose_likelihood import CosinePoseLikelihood, fit_scale
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes
from score_belief_actions import metrics
from score_endpoint_replay import collection_binding, load_supplements


MODES = ("rank32", "cosine32", "cosine_full")


def calibrate(data, replay):
    model = PoseBelief([t for block, t in data if block < 40] + replay, pose_key)
    likelihood = CosinePoseLikelihood(model)
    fit_scores, fit_truth = [], []
    for block, tape in data:
        if not 40 <= block < 44:
            continue
        keys = pose_key(tape["position"][:-1], tape["rotation"][:-1, 1], 100)
        labels = np.asarray([likelihood.node_columns.get(model.index.get(key, -1), -1) for key in keys])
        scores, _ = likelihood.compare(tape["projection_input"][:-1])
        fit_scores.append(scores[labels >= 0])
        fit_truth.append(labels[labels >= 0])
    truth = np.concatenate(fit_truth)
    return fit_scale(np.concatenate(fit_scores), truth), len(truth)


def resume_filter(model, tape, likelihood, scale):
    scores, nearest = likelihood.compare(tape["projection_input"][:-1])
    beliefs = {mode: [] for mode in MODES}
    for t, (values, detected) in enumerate(zip(scores, nearest, strict=True)):
        emissions = (model.likelihood(detected), likelihood.emission(values, scale, detected),
                     likelihood.emission(values, scale))
        previous = int(tape["actions"][t - 1]) if t else None
        for mode, weights in zip(MODES, emissions, strict=True):
            history = beliefs[mode]
            history.append(model.update(weights, history[-1] if history else None, previous))
    return {mode: np.asarray(trace) for mode, trace in beliefs.items()}


def run(root):
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    source = root.parent / "occurrence_projection_20261203_r1"
    data = list(tapes(source))
    replay = load_supplements(collection)["replay"]
    scale, calibration_queries = calibrate(data, replay)
    memory = [tape for block, tape in data if block < 44] + replay
    model = PoseModel(memory)
    localizer = PoseBelief(memory, pose_key)
    assert model.index == localizer.index
    likelihood = CosinePoseLikelihood(localizer)
    events = ArrivalEvents(model, memory)
    plans = []
    for entry in json.loads((root / "physical_panel.json").read_text()):
        goal = entry["goal"]
        targets = np.asarray([target["position"] for target in entry["targets"]])
        for choice in (0, 1):
            graph, continuation = events.solve(targets, choice, arrival_slack=True)
            plans.append((goal, targets, graph.action_values(continuation[-2])[:model.size]))
    with np.load(root.parent / "membership_prospective_all_20261201_r1/corrected.npz") as fit:
        fallback = fit["planned_action"]
    by_block = {}
    for block, tape in data:
        if block < 44:
            continue
        origin = tape["position"][:-1, :2]
        yaw = tape["rotation"][:-1, 1]
        keys = pose_key(origin, yaw, 100)
        known = np.asarray([model.index.get(key, -1) for key in keys])
        indices = np.flatnonzero(known >= 0)
        group = by_block.setdefault(block, {mode: {"localization": Counter(), "control": Counter()} for mode in MODES})
        for mode, trace in resume_filter(localizer, tape, likelihood, scale).items():
            top = trace.argmax(axis=1)
            location = localizer.keys[top]
            distance = np.linalg.norm(location[:, :2] * 100 - origin, axis=1)
            heading = np.abs((location[:, 2] * 15 - yaw + 180) % 360 - 180)
            true_mass = trace[indices, known[indices]]
            group[mode]["localization"].update(queries=len(trace), known=len(indices),
                exact=int(np.count_nonzero(top == known)), nearby=int(np.count_nonzero((distance <= 100) & (heading <= 20))),
                true_mass=float(true_mass.sum()), positive_true_mass=int(np.count_nonzero(true_mass > 0)))
            if mode != "cosine_full":
                trace = csr_matrix(trace)
            for goal, target, q in plans:
                outside = (np.linalg.norm(origin[:, None] - target[None], axis=-1) > 200).all(axis=1)
                use = outside & (known >= 0)
                estimate = trace[use] @ q
                default = fallback[tape["state"][:-1][use], goal]
                group[mode]["control"].update(metrics(estimate, q[known[use]], default))
    pooled = {mode: {"localization": Counter(), "control": Counter()} for mode in MODES}
    for group in by_block.values():
        for mode, totals in group.items():
            for section, counts in totals.items():
                pooled[mode][section].update(counts)
    return dict(binding=collection_binding(collection), scale=scale, calibration_queries=calibration_queries,
                pooled=pooled, by_block=by_block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

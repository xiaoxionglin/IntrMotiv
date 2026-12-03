"""Score crossed localizers on shared, held-out native reward-free trajectories."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from align_belief import align_belief
from arrival_events import ArrivalEvents
from cross_pose_filter import CrossPoseFilter
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes
from score_belief_actions import metrics
from score_endpoint_replay import collection_binding, load_supplements


def replay(cross, tape, candidates):
    query_keys = pose_key(tape["position"][:-1], tape["rotation"][:-1, 1], 100)
    previous = None
    posteriors = []
    summary = Counter()
    for i, (key, neighbors) in enumerate(zip(query_keys, candidates, strict=True)):
        visual = cross.visual
        emission = visual.likelihood(neighbors)
        previous = cross.update(emission, previous, int(tape["actions"][i - 1]) if i else None)
        estimate = int(previous.argmax())
        truth = visual.index.get(key, -1)
        close = np.linalg.norm(visual.keys[estimate, :2] * 100 - tape["position"][i, :2]) <= 100
        delta = abs((visual.keys[estimate, 2] * 15 - tape["rotation"][i, 1] + 180) % 360 - 180)
        summary.update(queries=1, true_pose_in_memory=int(truth >= 0),
                       in_visual_shortlist=int(truth >= 0 and emission[truth] > 0),
                       exact_map=int(estimate == truth), close_map=int(close and delta <= 20),
                       true_pose_mass=float(previous[truth]) if truth >= 0 else 0.)
        posteriors.append(previous)
    return np.asarray(posteriors), summary


def run(root):
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    projection = root.parent / "occurrence_projection_20261203_r1"
    all_data = list(tapes(projection))
    train = [tape for block, tape in all_data if block < 44]
    extra = load_supplements(collection)["uniform"]
    base, full = PoseBelief(train, pose_key), PoseBelief(train + extra, pose_key)
    workers = {f"{v}_views_{d}_dynamics": CrossPoseFilter(views, dynamics)
               for v, views in (("old", base), ("new", full)) for d, dynamics in (("old", base), ("new", full))}
    model = PoseModel(train)
    assert base.index == model.index
    events = ArrivalEvents(model, train)
    points = [[t["position"] for t in entry["targets"]]
              for entry in json.loads((root / "physical_panel.json").read_text())]
    plans = []
    for goal, target in enumerate(points):
        for choice in (0, 1):
            graph, values = events.solve(target, choice, arrival_slack=True)
            plans.append((goal, target, graph.action_values(values[-2])[:model.size]))
    with np.load(root.parent / "membership_prospective_all_20261201_r1/corrected.npz") as fit:
        fallback = fit["planned_action"]
    by_block = {}
    for block, tape in all_data:
        if block < 44:
            continue
        origin = tape["position"][:-1, :2]
        known = np.array([model.index.get(key, -1) for key in pose_key(origin, tape["rotation"][:-1, 1], 100)])
        visual_candidates = {v: v.visual_candidates(tape["projection_input"][:-1]) for v in (base, full)}
        group = by_block.setdefault(block, {name: {"localization": Counter(), "control": Counter()} for name in workers})
        for name, cross in workers.items():
            beliefs, localization = replay(cross, tape, visual_candidates[cross.visual])
            group[name]["localization"].update(localization)
            project = align_belief(cross.visual.index, model.index)
            projected = csr_matrix(np.asarray([project(p) for p in beliefs]))
            for goal, target, q in plans:
                outside = (np.linalg.norm(origin[:, None] - np.asarray(target), axis=2) > 200).all(axis=1)
                use = outside & (known >= 0)
                default = fallback[tape["state"][:-1][use], goal]
                estimate = projected[use] @ q
                group[name]["control"].update(metrics(estimate, q[known[use]], default))
    pooled = {name: {section: Counter() for section in ("localization", "control")} for name in workers}
    for group in by_block.values():
        for name, result in group.items():
            for section, counts in result.items():
                pooled[name][section].update(counts)
    return dict(binding=collection_binding(collection), by_block=by_block, pooled=pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

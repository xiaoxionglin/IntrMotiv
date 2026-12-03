"""Test within-cell motion transport on held-out randomized DMLab actions."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from arrival_events import ArrivalEvents, labels
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes
from score_endpoint_replay import collection_binding, load_supplements
from transport_observed_motion import transport_motion
from worker_logged_progress import corrected_value


def packet_rows(memory):
    origins, ends, yaw, end_yaw = [], [], [], []
    for tape in memory:
        origins.append(tape["position"][:-1, :2])
        ends.append(tape["position"][1:, :2])
        yaw.append(tape["rotation"][:-1, 1])
        end_yaw.append(tape["rotation"][1:, 1])
    return tuple(np.concatenate(part) for part in (origins, yaw, ends, end_yaw))


def action_rows(model):
    by_action = {}
    for i, row in enumerate(model.rows):
        by_action.setdefault(int(row), []).append(i)
    return by_action


def query_options(model, observed, by_action, xy, heading, key):
    origin, yaw, end, end_yaw = observed
    node = model.index.get(key, -1)
    options = {}
    if node >= 0:
        for a in range(model.actions):
            indices = by_action.get(node * model.actions + a)
            if indices is None:
                continue
            moved, rotation = transport_motion(xy, heading, origin[indices], yaw[indices],
                                               end[indices], end_yaw[indices])
            keys = pose_key(moved, rotation, 100)
            next_nodes = np.asarray([model.index.get(k, -1) for k in keys])
            options[a] = (indices, moved, keys, next_nodes)
    return node, options


def case_rows(model, observed, tape):
    query_xy = tape["position"][:-1, :2]
    query_yaw = tape["rotation"][:-1, 1]
    by_action = action_rows(model)
    return [query_options(model, observed, by_action, xy, yaw, key) for xy, yaw, key in
            zip(query_xy, query_yaw, pose_key(query_xy, query_yaw, 100), strict=True)]


def event_q(cases, inside, points, choice, continuation):
    estimates = np.zeros((len(cases), 5))
    for i, (_, options) in enumerate(cases):
        for a, (indices, endpoints, _, successors) in options.items():
            kept = inside[indices] < 0
            if not kept.any():
                continue
            observed = successors[kept]
            value = np.where(observed >= 0, continuation[observed], 0.)
            event = labels(endpoints[kept], points)
            value[event >= 0] = continuation[-2 + event[event >= 0]]
            estimates[i, a] = value.mean()
    return estimates


def run(root):
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    source = root.parent / "occurrence_projection_20261203_r1"
    all_data = list(tapes(source))
    supplements = load_supplements(collection)
    memory = [tape for block, tape in all_data if block < 44] + supplements["replay"] + supplements["uniform"]
    model = PoseModel(memory)
    observed = packet_rows(memory)
    event = ArrivalEvents(model, memory)
    plans = []
    for entry in json.loads((root / "physical_panel.json").read_text()):
        goal = entry["goal"]
        points = np.asarray([target["position"] for target in entry["targets"]])
        inside = labels(observed[0], points)
        for choice in (0, 1):
            graph, continuation = event.solve(points, choice, arrival_slack=True)
            values = continuation[-2]
            plans.append((goal, points, choice, inside, values, graph.action_values(values)[:model.size]))
    with np.load(root.parent / "membership_prospective_all_20261201_r1/corrected.npz") as fit:
        fallback = fit["planned_action"]
    by_block = {}
    seen = Counter()
    for block, tape in all_data:
        if block < 44:
            continue
        tape_id = seen[block]
        seen[block] += 1
        if tape_id % 2:
            continue
        actions = tape["actions"]
        assert np.array_equal(actions, np.random.default_rng(140003 + 100 * block + tape_id).integers(
            model.actions, size=len(actions)))
        positions = tape["position"][:, :2]
        next_keys = pose_key(positions[1:], tape["rotation"][1:, 1], 100)
        successors = np.asarray([model.index.get(k, -1) for k in next_keys])
        cases = case_rows(model, observed, tape)
        known = np.asarray([node for node, _ in cases])
        coverage = by_block.setdefault(block, dict(transition=Counter(), commands=Counter()))
        for i, (action, (_, options)) in enumerate(zip(actions, cases, strict=True)):
            if action not in options:
                continue
            indices, predicted, keys, _ = options[action]
            old = observed[2][indices]
            coverage["transition"].update(samples=1,
                observed_error=float(np.linalg.norm(old - positions[i+1], axis=1).mean()),
                transported_error=float(np.linalg.norm(predicted - positions[i+1], axis=1).mean()),
                observed_contains=int(successors[i] >= 0 and successors[i] in model.successors[indices]),
                transported_contains=int(next_keys[i] in keys))
        for goal, points, choice, inside, continuation, q in plans:
            use = (known >= 0) & (labels(positions[:-1], points) < 0)
            original = q[known[use]]
            transported = event_q([cases[i] for i in np.flatnonzero(use)], inside, points, choice, continuation)
            default = fallback[tape["state"][:-1][use], goal]
            old_action = np.where(original.max(axis=1) > 0, original.argmax(axis=1), default)
            new_action = np.where(transported.max(axis=1) > 0, transported.argmax(axis=1), default)
            actual = successors[use]
            estimate = np.where(actual >= 0, continuation[actual], 0.)
            terminal = labels(positions[1:][use], points)
            estimate[terminal >= 0] = continuation[-2 + terminal[terminal >= 0]]
            coverage["commands"].update(queries=int(use.sum()), changed=int(np.count_nonzero(old_action != new_action)),
                original_value=float(corrected_value(original, old_action, actions[use], estimate, model.actions).sum()),
                transported_value=float(corrected_value(original, new_action, actions[use], estimate, model.actions).sum()))
    pooled = {name: Counter() for name in ("transition", "commands")}
    for block in by_block.values():
        for name, statistics in block.items():
            pooled[name].update(statistics)
    return dict(binding=collection_binding(collection), pooled=pooled, by_block=by_block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

"""Compare near-goal adaptive pose cells with a common coarse continuation."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from adaptive_pose import AdaptiveArrivalEvents, AdaptivePose
from arrival_events import ArrivalEvents, labels
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes
from score_endpoint_replay import collection_binding, load_supplements
from worker_logged_progress import corrected_value


MODES = ("coarse", "local_fine", "local_fine_backoff", "retained_parent")


def observed_rows(model, destinations, parents=None):
    rows = {}
    for i, (row, successor) in enumerate(zip(model.rows, model.successors, strict=True)):
        if parents is not None:
            action = row % model.actions
            row = parents[row // model.actions] * model.actions + action
        rows.setdefault(int(row), Counter())[destinations[successor]] += 1
    return rows


def transition_mass(counts, nodes, actions, actual):
    total = Counter()
    for node, action, successor in zip(nodes, actions, actual, strict=True):
        if node < 0:
            continue
        row = counts.get(int(node * 5 + action))
        if row:
            total.update(supported=1, successor_witnessed=int(successor in row),
                         mass=row[successor] / row.total())
    return total


def run(root):
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    source = root.parent / "occurrence_projection_20261203_r1"
    all_data = list(tapes(source))
    supplements = load_supplements(collection)
    memory = [tape for block, tape in all_data if block < 44] + supplements["replay"] + supplements["uniform"]
    coarse = PoseModel(memory)
    coarse_rows = observed_rows(coarse, list(coarse.index))
    coarse_event = ArrivalEvents(coarse, memory)
    with np.load(root.parent / "membership_prospective_all_20261201_r1/corrected.npz") as fit:
        fallback = fit["planned_action"]

    tapes_by_block = {}
    for block, tape in all_data:
        if block >= 44:
            tapes_by_block.setdefault(block, []).append(tape)
    pooled = {mode: Counter() for mode in MODES}
    by_block = {block: {mode: Counter() for mode in MODES} for block in tapes_by_block}
    for entry in json.loads((root / "physical_panel.json").read_text()):
        goal = entry["goal"]
        points = np.asarray([target["position"] for target in entry["targets"]])
        fine = AdaptivePose(memory, points)
        parent_destinations = [fine.parent_keys[i] for i in fine.parents]
        direct = observed_rows(fine, parent_destinations)
        parent = observed_rows(fine, parent_destinations, fine.parents)
        retained = AdaptivePose(memory, points, preserve_parent=True)
        retained_event = AdaptiveArrivalEvents(retained, memory, backoff=True)
        fine_event = AdaptiveArrivalEvents(fine, memory)
        backed_event = AdaptiveArrivalEvents(fine, memory, backoff=True)
        plans = []
        for choice in (0, 1):
            values = []
            for event in (coarse_event, fine_event, backed_event, retained_event):
                graph, continuation = event.solve(points, choice, arrival_slack=True)
                values.append(graph.action_values(continuation[-2])[:-2])
                if event is coarse_event:
                    reference = continuation[-2]
            plans.append((choice, values, reference))
        for block, block_tapes in tapes_by_block.items():
            for tape_id in range(0, len(block_tapes), 2):
                tape = block_tapes[tape_id]
                logged = tape["actions"]
                rng = np.random.default_rng(140003 + 100 * block + tape_id)
                assert np.array_equal(logged, rng.integers(5, size=len(logged)))
                xy = tape["position"][:, :2]
                keys, coarse_keys = fine.keys(tape["position"], tape["rotation"][:, 1])
                original_index = np.asarray([coarse.index.get(key, -1) for key in coarse_keys])
                refined_index = np.asarray([fine.index.get(key, -1) for key in keys])
                retained_index = np.asarray([retained.index.get(key, retained.index.get((0, *parent_key), -1))
                                             for key, parent_key in zip(keys, coarse_keys, strict=True)])
                minimum = np.linalg.norm(xy[:-1, None] - points[None], axis=-1).min(axis=1)
                use = (minimum > 200) & (minimum <= 300) & (original_index[:-1] >= 0)
                shared = original_index[:-1][use]
                local = refined_index[:-1][use]
                retained_local = retained_index[:-1][use]
                actual = [coarse_keys[i + 1] for i in np.flatnonzero(use)]
                actions = logged[use]
                same_support = transition_mass(coarse_rows, shared, actions, actual)
                local_support = transition_mass(direct, local, actions, actual)
                needs_parent = [i for i, (node, action) in enumerate(zip(local, actions, strict=True))
                                if node >= 0 and node * 5 + int(action) not in direct]
                parent_support = transition_mass(parent, fine.parents[local[needs_parent]], actions[needs_parent],
                                                 [actual[i] for i in needs_parent])
                recovered = [i for i, index in enumerate(local) if index < 0 and retained_local[i] >= 0]
                parent_indices = retained.parents[retained_local[recovered]]
                recovered_support = transition_mass(parent, parent_indices, actions[recovered],
                                                    [actual[i] for i in recovered])
                for mode, counts in zip(MODES, (same_support, local_support, local_support + parent_support,
                                                 local_support + parent_support + recovered_support), strict=True):
                    by_block[block][mode].update(transition_queries=int(use.sum()))
                    by_block[block][mode].update(counts)
                for choice, values, continuation in plans:
                    common_q = values[0][shared]
                    endpoint = original_index[1:][use]
                    observed = np.where(endpoint >= 0, continuation[endpoint], 0.)
                    event = labels(xy[1:][use], points)
                    observed[event >= 0] = continuation[-2 + event[event >= 0]]
                    default = fallback[tape["state"][:-1][use], goal]
                    for mode, matrix, indices in zip(MODES, values, (shared, local, local, retained_local), strict=True):
                        q = np.where(indices[:, None] >= 0, matrix[indices], 0.)
                        selected = np.where(q.max(axis=1) > 0, q.argmax(axis=1), default)
                        outcome = corrected_value(common_q, selected, actions, observed, 5)
                        by_block[block][mode].update(commands=len(outcome), actionable=int(np.count_nonzero(q.max(axis=1) > 0)),
                                                     corrected_value=float(outcome.sum()))
    for block in by_block.values():
        for mode, counts in block.items():
            pooled[mode].update(counts)
    return dict(binding=collection_binding(collection), pooled=pooled, by_block=by_block)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

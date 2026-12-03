"""Screen causal worker dispatch on held-out reward-free DMLab observations."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from arrival_events import ArrivalEvents
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes
from score_belief_actions import observation_beliefs
from score_endpoint_memory_panel import MODES
from score_endpoint_replay import collection_binding, load_supplements
from score_memory_arbitration import regret_summary
from worker_evidence import choose_action, predictive_evidence
from worker_logged_progress import corrected_value


def worker_evidence(localizer, beliefs, actions, emission, union_index):
    columns = [union_index[key] for key in localizer.index]
    in_model = emission[:, columns]
    predicted = np.zeros_like(in_model)
    for action, transition in enumerate(localizer.transitions):
        time = np.flatnonzero(actions[:-1] == action)
        predicted[time + 1] = (transition @ beliefs[time].T).T.toarray()
    score = predictive_evidence(predicted, in_model, emission.mean(axis=1), localizer.recovery)
    score[0] = 1.
    return score


def run(root, uniform_progress=False):
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    source = root.parent / "occurrence_projection_20261203_r1"
    data = list(tapes(source))
    archive = [tape for block, tape in data if block < 44]
    extra = load_supplements(collection)
    memories = [archive, archive + extra["replay"], archive + extra["uniform"]]
    union = archive + extra["replay"] + extra["uniform"]
    shared = PoseBelief(union, pose_key)
    workers = [PoseBelief(memory, pose_key) for memory in memories]
    models = [PoseModel(memory) for memory in memories] + [PoseModel(union)]
    assert [worker.index for worker in workers] == [model.index for model in models[:3]]
    assert models[-1].index == shared.index
    events = [ArrivalEvents(model, memory) for model, memory in zip(models, [*memories, union], strict=True)]
    targets = [[target["position"] for target in entry["targets"]]
               for entry in json.loads((root / "physical_panel.json").read_text())]
    plans = []
    for goal, target in enumerate(targets):
        for choice in (0, 1):
            values = []
            for model, event in zip(models, events, strict=True):
                graph, continuation = event.solve(target, choice, arrival_slack=True)
                values.append(graph.action_values(continuation[-2])[:model.size])
            plans.append((goal, target, choice, values, continuation[-2]))
    with np.load(root.parent / "membership_prospective_all_20261201_r1/corrected.npz") as fit:
        fallback = fit["planned_action"]
    by_block = {}
    alternatives = ("fixed_replay", "raw_value", "predictive_evidence")
    seen = Counter()
    for block, tape in data:
        if block < 44:
            continue
        tape_id = seen[block]
        seen[block] += 1
        if uniform_progress:
            if tape_id % 2:
                continue
            rng = np.random.default_rng(140003 + 100 * block + tape_id)
            assert np.array_equal(tape["actions"], rng.integers(5, size=len(tape["actions"])))
        origin = tape["position"][:-1, :2]
        keys = pose_key(origin, tape["rotation"][:-1, 1], 100)
        known = np.array([shared.index.get(key, -1) for key in keys])
        posterior = [observation_beliefs(worker, tape)[1] for worker in workers]
        emission = np.asarray([shared.likelihood(row) for row in shared.visual_candidates(tape["projection_input"][:-1])])
        evidence = np.stack([worker_evidence(worker, belief, tape["actions"], emission, shared.index)
                             for worker, belief in zip(workers, posterior, strict=True)], axis=1)
        group = by_block.setdefault(block, {name: Counter() for name in alternatives})
        if uniform_progress:
            next_pose = tape["position"][1:, :2]
            next_keys = pose_key(next_pose, tape["rotation"][1:, 1], 100)
            successor = np.array([shared.index.get(key, -1) for key in next_keys])
        for goal, target, choice, values, continuation in plans:
            outside = (np.linalg.norm(origin[:, None] - np.asarray(target), axis=2) > 200).all(axis=1)
            use = outside & (known >= 0)
            default = fallback[tape["state"][:-1][use], goal]
            estimates = np.stack([belief[use] @ q for belief, q in zip(posterior, values[:3], strict=True)], axis=1)
            replay = estimates[:, 1]
            raw, _ = choose_action(estimates, np.ones_like(evidence[use]), default)
            dispatch, picked = choose_action(estimates, evidence[use], default)
            fixed = np.where(replay.max(axis=1) > 0, replay.argmax(axis=1), default)
            truth = values[-1][known[use]]
            if uniform_progress:
                selected_successor = successor[use]
                observed = np.where(selected_successor < 0, 0., continuation[selected_successor])
                next_distance = np.linalg.norm(next_pose[use, None] - np.asarray(target), axis=2)
                observed[next_distance[:, choice] <= 200] = 128 / 129
                observed[next_distance[:, 1 - choice] <= 200] = 0.
                logged = tape["actions"][use]
            for name, actions in zip(alternatives, (fixed, raw, dispatch), strict=True):
                group[name].update(regret_summary(truth, actions))
                if uniform_progress:
                    corrected = corrected_value(truth, actions, logged, observed, 5)
                    group[name].update(progress_queries=len(corrected), corrected_value_sum=float(corrected.sum()),
                                       logged_matches=int(np.count_nonzero(actions == logged)))
            group["predictive_evidence"].update(changed_vs_raw=int(np.count_nonzero(dispatch != raw)))
            for index, mode in enumerate(MODES):
                group["predictive_evidence"].update({f"chose_{mode}": int(np.count_nonzero(picked == index))})
    pooled = {name: Counter() for name in alternatives}
    for result in by_block.values():
        for name, counts in result.items():
            pooled[name].update(counts)
    return dict(binding=collection_binding(collection), uniform_progress=uniform_progress, by_block=by_block, pooled=pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--uniform-progress", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve(), args.uniform_progress), indent=2))

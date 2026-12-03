"""Compare memory arbitration on identical held-out physical states and command queries."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from arrival_events import ArrivalEvents
from memory_arbitration import robust_action
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes
from score_belief_actions import observation_beliefs
from score_endpoint_replay import collection_binding, load_supplements


def regret_summary(q, actions):
    best = q.max(axis=1)
    active = best > 0
    chosen = q[np.arange(len(q)), actions][active]
    return dict(queries=int(active.sum()), optimal=int(np.isclose(chosen, best[active]).sum()),
                zero_value=int(np.count_nonzero(chosen <= 0)),
                total_regret=float((best[active] - chosen).sum()))


def run(root):
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    source = root.parent / "occurrence_projection_20261203_r1"
    all_data = list(tapes(source))
    archive = [tape for block, tape in all_data if block < 44]
    memories = (archive, archive + load_supplements(collection)["uniform"])
    models = [PoseModel(memory) for memory in memories]
    localizers = [PoseBelief(memory, pose_key) for memory in memories]
    assert all(model.index == localizer.index for model, localizer in zip(models, localizers, strict=True))
    events = [ArrivalEvents(model, memory) for model, memory in zip(models, memories, strict=True)]
    points = [[t["position"] for t in entry["targets"]]
              for entry in json.loads((root / "physical_panel.json").read_text())]
    plans = []
    for goal, target in enumerate(points):
        for choice in (0, 1):
            values = []
            for model, event in zip(models, events, strict=True):
                graph, continuation = event.solve(target, choice, arrival_slack=True)
                values.append(graph.action_values(continuation[-2])[:model.size])
            plans.append((goal, target, values))
    with np.load(root.parent / "membership_prospective_all_20261201_r1/corrected.npz") as fit:
        fallback = fit["planned_action"]
    by_block = {}
    scorers = ("original_oracle", "augmented_oracle")
    alternatives = ("original", "augmented", "minimax_regret")
    for block, tape in all_data:
        if block < 44:
            continue
        origin = tape["position"][:-1, :2]
        keys = pose_key(origin, tape["rotation"][:-1, 1], 100)
        known = [np.array([model.index.get(key, -1) for key in keys]) for model in models]
        belief = [observation_beliefs(localizer, tape)[1] for localizer in localizers]
        outcomes = by_block.setdefault(block, {s: {a: Counter() for a in alternatives} for s in scorers})
        for goal, target, values in plans:
            outside = (np.linalg.norm(origin[:, None] - np.asarray(target), axis=2) > 200).all(axis=1)
            use = outside & (known[0] >= 0)
            default = fallback[tape["state"][:-1][use], goal]
            old, new = (posterior[use] @ q for posterior, q in zip(belief, values, strict=True))
            decisions = dict(original=np.where(old.max(axis=1) > 0, old.argmax(axis=1), default),
                             augmented=np.where(new.max(axis=1) > 0, new.argmax(axis=1), default),
                             minimax_regret=robust_action(old, new, default))
            for scorer, indices, q in zip(scorers, known, values, strict=True):
                truth = q[indices[use]]
                for name, actions in decisions.items():
                    outcomes[scorer][name].update(regret_summary(truth, actions))
    pooled = {s: {a: Counter() for a in alternatives} for s in scorers}
    for outcomes in by_block.values():
        for scorer, variants in outcomes.items():
            for name, counts in variants.items():
                pooled[scorer][name].update(counts)
    return dict(binding=collection_binding(collection), by_block=by_block, pooled=pooled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

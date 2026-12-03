"""Compare supported-transition planning with the original on uniform logged actions."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_control import PoseModel
from score import tapes
from support_model import SupportModel, fit_strength, logged_transitions


def run(root, panel):
    data = list(tapes(root))
    strength = fit_strength(data)
    train = [tape for block, tape in data if block < 44]
    original, candidate = PoseModel(train), SupportModel(train, strength)
    assert original.index == candidate.index
    edges = set(zip(original.rows, original.successors))
    solutions = []
    for item in panel:
        targets = np.asarray([target["position"] for target in item["targets"]])
        for choice in (0, 1):
            old_policy, old_value = original.solve(targets, choice)
            new_policy, _ = candidate.solve(targets, choice)
            solutions.append((targets, choice, old_policy[-1], new_policy[-1], old_value[-2]))

    calibration, results = [], []
    for block in range(44, 48):
        tapes_at_start = (tape for b, tape in data if b == block)
        for i, tape in enumerate(tapes_at_start):
            nodes, rows, counts = logged_transitions(original, tape)
            actual_supported = np.asarray([(row, dest) in edges for row, dest in zip(rows, nodes[1:])])
            known = counts > 0
            predicted_support = counts[known] / (counts[known] + strength)
            calibration.append(dict(block=block, tape=i, queries=int(known.sum()),
                                    observed=int(actual_supported[known].sum()),
                                    mass=float(predicted_support.sum()),
                                    old_brier_sum=int((~actual_supported[known]).sum()),
                                    new_brier_sum=float(np.square(predicted_support - actual_supported[known]).sum())))
            if i % 2:
                continue
            actions = tape["actions"]
            rng = np.random.default_rng(140003 + 100 * block + i)
            assert np.array_equal(actions, rng.integers(original.actions, size=len(actions)))
            xy = tape["position"][:, :2]
            row = dict(block=block, tape=i, eligible=0, changed=0, baseline_matches=0, candidate_matches=0,
                       baseline_supported=0, candidate_supported=0, baseline_progress=0., candidate_progress=0.)
            for targets, choice, old_policy, new_policy, continuation in solutions:
                distance = np.linalg.norm(xy[:, None] - targets[None], axis=-1)
                eligible = ((nodes[:-1] >= 0) & (distance[:-1] > 200).all(axis=1)
                            & (old_policy[nodes[:-1]] >= 0) & (new_policy[nodes[:-1]] >= 0))
                origin = nodes[:-1][eligible]
                chosen = [policy[origin] for policy in (old_policy, new_policy)]
                delta = (np.where(nodes[1:] >= 0, continuation[nodes[1:]], 0.)[eligible]
                         - continuation[origin])
                target_hit = distance[1:, choice][eligible] <= 200
                rival_hit = distance[1:, 1-choice][eligible] <= 200
                delta[target_hit] = 1 - continuation[origin[target_hit]]
                delta[rival_hit] = -continuation[origin[rival_hit]]
                row["eligible"] += int(eligible.sum())
                row["changed"] += int((chosen[0] != chosen[1]).sum())
                for name, selected in zip(("baseline", "candidate"), chosen):
                    match = actions[eligible] == selected
                    row[f"{name}_matches"] += int(match.sum())
                    row[f"{name}_supported"] += int((match & actual_supported[eligible]).sum())
                    row[f"{name}_progress"] += float(delta[match].sum())
            results.append(row)
    return dict(strength=strength, calibration=calibration, rows=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    panel = json.loads((args.archive / "physical_panel.json").read_text())
    print(json.dumps(run(args.archive, panel), indent=2))

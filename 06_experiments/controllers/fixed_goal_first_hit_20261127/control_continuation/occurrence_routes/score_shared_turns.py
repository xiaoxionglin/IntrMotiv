"""Verify pose-action completions on held-out reward-free transitions."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_control import PoseModel
from pose_support import pose_key, zone
from score import tapes
from shared_turns import SharedTurns


def run(root, panel):
    data = list(tapes(root))
    train = [tape for block, tape in data if block < 44]
    original, candidate = PoseModel(train), SharedTurns(train)
    assert original.index == candidate.index
    predicted = {(row, dest): mass for row, dest, mass in
                 zip(candidate.turn_rows, candidate.turn_destinations, candidate.turn_mass)}
    populated = set(candidate.turn_rows)
    solutions = []
    for item in panel:
        targets = np.asarray([target["position"] for target in item["targets"]])
        for choice in (0, 1):
            flags = zone(original.position, targets, original.width, choice)
            base, new = [model.solve_regions(flags, choice)[0][-1] >= 0
                         for model in (original, candidate)]
            assert not (base & ~new).any()
            solutions.append((targets, base, new))

    results = []
    for block, tape in data:
        if block < 44:
            continue
        x = tape["position"][:, :2]
        nodes = [original.index.get(key, -1) for key in pose_key(x, tape["rotation"][:, 1], original.width)]
        counts = np.zeros((original.actions, 4))
        for current, successor, action in zip(nodes[:-1], nodes[1:], tape["actions"]):
            row = current * original.actions + action
            if current < 0 or original.counts[row]:
                continue
            probability = predicted.get((row, successor), 0)
            counts[action] += [1, row in populated, probability > 0, probability]

        known = np.asarray(nodes[:-1]) >= 0
        state = np.asarray(nodes[:-1])[known]
        old_count = new_count = eligible = 0
        for targets, base, new in solutions:
            outside = (np.linalg.norm(x[:-1][known, None] - targets[None], axis=-1) > 200).all(axis=1)
            eligible += int(outside.sum())
            old_count += int((base[state] & outside).sum())
            new_count += int((new[state] & outside).sum())
        results.append(dict(block=block, counts=counts.tolist(), eligible=eligible,
                            original_path=old_count, shared_turn_path=new_count))
    return dict(graph_nodes=original.size, observed_rows=int(np.count_nonzero(original.counts)),
                filled_rows=len(populated), turn_probability=candidate.turn_probability.tolist(),
                rows=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    panel = json.loads((args.archive / "physical_panel.json").read_text())
    print(json.dumps(run(args.archive, panel), indent=2))

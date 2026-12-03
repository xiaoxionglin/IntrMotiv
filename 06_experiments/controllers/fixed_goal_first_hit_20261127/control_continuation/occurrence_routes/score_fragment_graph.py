"""Compare direct and composed two-step predictions on held-out reward-free tapes."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from fragment_graph import FragmentGraph
from pose_support import pose_key
from score import tapes


def run(root, panel):
    data = list(tapes(root))
    model = FragmentGraph(tape for block, tape in data if block < 44)
    edges = defaultdict(Counter)
    for row, destination in zip(model.rows, model.successors, strict=True):
        edges[row][destination] += 1
    fragments = Counter(zip(model.fragment_rows, model.destination, strict=True))
    solutions = []
    for entry in panel:
        targets = np.asarray([target["position"] for target in entry["targets"]])
        for choice in (0, 1):
            ordinary, _ = model.solve(targets, choice)
            augmented, _ = model.solve_fragments(targets, choice)
            solutions.append((targets, ordinary[-1], augmented[-1]))

    results = []
    for block, tape in data:
        if block < 44:
            continue
        x = tape["position"][:, :2]
        nodes = np.asarray([model.index.get(key, -1) for key in
                            pose_key(x, tape["rotation"][:, 1], model.width)])
        actions = tape["actions"]
        row = dict(block=block, known_origins=0, matched_word=0,
                   direct_supported=0, composed_supported=0, direct_mass=0., composed_mass=0.,
                   direct_log_loss=0., composed_log_loss=0., eligible=0, original_path=0,
                   fragment_path=0, fragment_chosen=0)
        for origin, dest, first, second in zip(nodes[:-2], nodes[2:], actions[:-1], actions[1:], strict=True):
            if origin < 0:
                continue
            row["known_origins"] += 1
            word = (origin * model.actions + first) * model.actions + second
            n = model.fragment_counts[word]
            if n == 0:
                continue
            row["matched_word"] += 1
            direct = fragments[word, dest] / n
            first_row = origin * model.actions + first
            composed = 0.
            for intermediate, count in edges[first_row].items():
                step_row = intermediate * model.actions + second
                if model.counts[step_row]:
                    composed += (count / model.counts[first_row]
                                 * edges[step_row][dest] / model.counts[step_row])
            for name, probability in (("direct", direct), ("composed", composed)):
                row[f"{name}_supported"] += int(probability > 0)
                row[f"{name}_mass"] += float(probability)
                row[f"{name}_log_loss"] += float(-np.log(max(probability, 1e-6)))
        keep = nodes[:-1] >= 0
        states = nodes[:-1][keep]
        for targets, baseline, augmented in solutions:
            outside = (np.linalg.norm(x[:-1][keep, None] - targets[None], axis=-1) > 200).all(axis=1)
            row["eligible"] += int(outside.sum())
            row["original_path"] += int((outside & (baseline[states] >= 0)).sum())
            row["fragment_path"] += int((outside & (augmented[states] >= 0)).sum())
            row["fragment_chosen"] += int((outside & (augmented[states] >= model.actions)).sum())
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    panel = json.loads((args.archive / "physical_panel.json").read_text())
    print(json.dumps(run(args.archive, panel), indent=2))

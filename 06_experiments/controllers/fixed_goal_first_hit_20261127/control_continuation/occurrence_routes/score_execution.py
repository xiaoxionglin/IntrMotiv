"""Audit matched occurrence interventions and score physical first arrival."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rollout import arrival

MODES = (("identity", 0), ("sensory", 0), ("sensory", 1), ("physical", 0), ("physical", 1))
SEEDS = range(847000, 847016)


def score_pair(paths, points):
    assert [(row["mode"], row["choice"]) for row in paths] == list(MODES)
    initial = paths[0]["position"][0]
    for path in paths:
        assert path["position"][0] == initial
        n = len(path["actions"])
        assert n <= 128 and (path["native_done"] or n == 128)
        assert len(path["position"]) == len(path["winners"]) == n + int(not path["native_done"])
        assert path["physical"] == arrival(path, points)
    observations = [path["physical"] for path in paths]
    if observations[0]["already_inside"]:
        assert all(x["already_inside"] for x in observations)
        return None

    result = {}
    for mode, pair in zip(("identity", "sensory", "physical"),
                          ((observations[0], observations[0]), observations[1:3], observations[3:5])):
        intended = sum(x["first"] == choice for choice, x in enumerate(pair))
        rival = sum(x["first"] == 1 - choice for choice, x in enumerate(pair))
        result[mode] = dict(intended_first=intended, rival_first=rival,
                            target_arrivals=sum(x["times"][choice] is not None
                                                for choice, x in enumerate(pair)))
    return result


def score(root, seeds=SEEDS):
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    panel = root / "physical_panel.json"
    commands = json.loads(panel.read_text())
    source = root.parent / "membership_prospective_all_20261201_r1/release.sha256"
    binding = [digest(root / "execution.sha256"), digest(panel), digest(source)]
    report = []
    paired = {mode: np.zeros(len(seeds)) for mode in ("sensory", "physical")}
    eligible = np.zeros(len(seeds), int)
    for entry in commands:
        g, targets = entry["goal"], entry["targets"]
        points = [t["position"] for t in targets]
        row = dict(goal=g, enrolled=len(targets) == 2, eligible_starts=0, initially_inside=0, outcomes={})
        if row["enrolled"]:
            assert np.linalg.norm(np.subtract(*points)) > 400
            for i, seed in enumerate(seeds):
                packet = root / "execution" / f"{g}_{seed}"
                path = packet / "paths.json"
                receipt = json.loads((packet / "receipt.json").read_text())
                assert receipt == dict(binding=[*binding, g, seed], files={"paths.json": digest(path)})
                outcome = score_pair(json.loads(path.read_text()), points)
                if outcome is None:
                    row["initially_inside"] += 1
                    continue
                row["eligible_starts"] += 1
                eligible[i] += 1
                for mode, counts in outcome.items():
                    totals = row["outcomes"].setdefault(mode, {k: 0 for k in counts})
                    for key, count in counts.items():
                        totals[key] += count
                    if mode in paired:
                        paired[mode][i] += counts["intended_first"] - counts["rival_first"]
        report.append(row)

    valid = np.flatnonzero(eligible > 0)
    estimates = {}
    if valid.size:
        # Keep all enrolled commands at the same reset together.
        draws = np.random.default_rng(20261203).choice(valid, size=(10000, len(valid)))
        for mode, difference in paired.items():
            samples = difference[draws].sum(axis=1) / (2 * eligible[draws].sum(axis=1))
            estimates[mode] = dict(
                intended_minus_rival=float(difference.sum() / (2 * eligible.sum())),
                seed_interval=np.quantile(samples, [.025, .975]).tolist(),
            )
    return dict(reset_seeds=list(seeds), by_goal=report, pooled=estimates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed-count", type=int, choices=range(1, len(SEEDS) + 1), default=len(SEEDS))
    args = parser.parse_args()
    print(json.dumps(score(args.root, SEEDS[:args.seed_count]), indent=2))

"""Audit where frozen-worker action sequences first diverge on fresh resets."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from relative_prospective import HORIZON, RELEASE, SEEDS, binding
from score_route_order import read_packet


def classify(before, after, baseline_hit, candidate_hit):
    """Classify the first changed action relative to the first target entry."""
    fork = next((t for t, (a, b) in enumerate(zip(before, after, strict=True)) if a != b), None)
    if fork is None:
        assert baseline_hit == candidate_hit
        return "identical"
    earliest = min(baseline_hit, candidate_hit)
    if fork >= earliest:
        assert baseline_hit == candidate_hit
        return "after_target"
    if baseline_hit == candidate_hit == np.inf:
        return "different_both_miss"
    if baseline_hit == np.inf:
        return "gained"
    if candidate_hit == np.inf:
        return "lost"
    if candidate_hit < baseline_hit:
        return "faster"
    if candidate_hit > baseline_hit:
        return "slower"
    return "different_same_arrival"


def entry(path, target):
    positions = np.asarray(path["position"])
    hits = np.flatnonzero(np.linalg.norm(positions - target, axis=1) <= 200)
    return int(hits[0]) if len(hits) else np.inf


def audit(root):
    panel = json.loads((root / "physical_panel.json").read_text())
    totals = Counter()
    by_seed = {}
    seen = set()
    for seed in SEEDS:
        fingerprints = set()
        trial_counts = Counter()
        for goal, row in enumerate(panel):
            points = np.asarray([target["position"] for target in row["targets"]])
            paths = read_packet(root / RELEASE / f"{goal}_{seed}", binding(root, goal, seed))
            assert [(r["mode"], r["choice"]) for r in paths] == [
                (mode, c) for mode in ("union_visual", "repeat_visual") for c in (0, 1)]
            fingerprints.update(p["start"] for p in paths)
            for before, after in zip(paths[:2], paths[2:], strict=True):
                choice = before["choice"]
                assert after["choice"] == choice
                assert len(before["actions"]) == len(after["actions"]) == HORIZON
                assert before["position"][0] == after["position"][0]
                if (np.linalg.norm(before["position"][0] - points, axis=1) <= 200).any():
                    trial_counts.update(initially_satisfied=1)
                    continue
                kind = classify(before["actions"], after["actions"], entry(before, points[choice]),
                                entry(after, points[choice]))
                trial_counts.update({kind: 1, "eligible": 1})
        fingerprint, = fingerprints
        assert fingerprint not in seen
        seen.add(fingerprint)
        by_seed[seed] = trial_counts
        totals.update(trial_counts)
    return dict(pooled=totals, by_seed=by_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive.resolve()), indent=2))

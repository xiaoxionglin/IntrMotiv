"""Diagnose an occurrence with misses in the complete fresh-start panel."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from endpoint_prospective import CONFIRMATION_SEEDS
from rollout import arrival
from score_endpoint_prospective import read


def trace_metrics(path, points, choice):
    distance = np.linalg.norm(np.asarray(path["position"]) - points[choice], axis=1)
    times = arrival(path, points)["times"]
    return dict(times=times, min_distance=float(distance.min()), fallback=sum(path["pose_fallback"]))


def audit(root, goal, choice):
    panel = json.loads((root / "physical_panel.json").read_text())
    points = [np.asarray([t["position"] for t in entry["targets"]]) for entry in panel]
    result = []
    first_witness = Counter()
    for seed in CONFIRMATION_SEEDS:
        nominal = read(root, goal, seed, points[goal])[choice]
        if nominal["physical"]["already_inside"]:
            continue
        paths = {(g, c): path for g in range(16)
                 for c, path in enumerate(read(root, g, seed, points[g]))}
        fingerprint = nominal["start_sha256"]
        assert all(path["start_sha256"] == fingerprint for path in paths.values())
        witnesses = []
        for (g, c), path in paths.items():
            physical = arrival(path, points[goal])
            if physical["times"][choice] is None or (g, c) == (goal, choice):
                continue
            witnesses.append(dict(goal=g, choice=c, first=physical["first"] == choice,
                                  target_time=physical["times"][choice]))
            if physical["first"] == choice:
                first_witness[f"{g}:{c}"] += 1
        witnesses.sort(key=lambda r: (not r["first"], r["target_time"], r["goal"], r["choice"]))
        result.append(dict(seed=seed, nominal=trace_metrics(nominal, points[goal], choice),
                           witnesses=len(witnesses), first_witnesses=sum(w["first"] for w in witnesses),
                           fastest=witnesses[0] if witnesses else None))
    return dict(goal=goal, choice=choice, rows=result, first_witness_frequency=first_witness)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("goal", type=int, choices=range(16))
    parser.add_argument("choice", type=int, choices=(0, 1))
    args = parser.parse_args()
    print(json.dumps(audit(args.archive.resolve(), args.goal, args.choice), indent=2))

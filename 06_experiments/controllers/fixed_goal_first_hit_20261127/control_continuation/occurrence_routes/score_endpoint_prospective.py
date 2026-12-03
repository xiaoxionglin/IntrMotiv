"""Verify the frozen endpoint worker and score fresh-start command control."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from endpoint_prospective import CONFIRMATION_SEEDS, PARITY_SEED
from rollout import arrival
from score_blind_dispatch import dispatch
from score_route_order import digest, read_packet


MODE = "arrival_events_graph"


def source_binding(root, goal, seed):
    return [digest(root / "physical_panel.json"),
            digest(root.parent / "membership_prospective_all_20261201_r1/release.sha256"),
            goal, seed, digest(root.parent / "occurrence_projection_20261203_r1/release.sha256")]


def read(root, goal, seed, points):
    binding = [digest(root / "endpoint_prospective_native_r1.sha256"), *source_binding(root, goal, seed)]
    paths = read_packet(root / "endpoint_prospective" / f"{goal}_{seed}", binding)
    assert [(p["mode"], p["choice"]) for p in paths] == [(MODE, 0), (MODE, 1)]
    fingerprint = paths[0]["start_sha256"]
    assert len(fingerprint) == 64 and paths[1]["start_sha256"] == fingerprint
    assert paths[0]["position"][0] == paths[1]["position"][0]
    for path in paths:
        assert path["physical"] == arrival(path, points)
        assert len(path["actions"]) == 128 or path["native_done"]
    return paths


def gate(root, goal, targets):
    paths = read(root, goal, PARITY_SEED, targets[goal])
    earlier = [digest(root / "arrival_events_native_r1.sha256"), *source_binding(root, goal, PARITY_SEED)]
    original = read_packet(root / "arrival_events" / f"{goal}_{PARITY_SEED}", earlier)[-2:]
    assert [{k: v for k, v in p.items() if k != "start_sha256"} for p in paths] == original
    return dict(parity=True, goal=goal, seed=PARITY_SEED, start_sha256=paths[0]["start_sha256"])


def audit(root, targets):
    totals, by_seed, by_occurrence = Counter(), {}, {}
    signatures = set()
    for seed in CONFIRMATION_SEEDS:
        grid, signatures_at_seed = {}, set()
        for goal in range(len(targets)):
            for path in read(root, goal, seed, targets[goal]):
                signatures_at_seed.add(path["start_sha256"])
                grid[goal, path["choice"]] = np.asarray(path["position"])
        signature, = signatures_at_seed
        if signature in signatures:
            raise ValueError(f"Reset {seed} duplicated an earlier state")
        signatures.add(signature)
        initial = grid[0, 0][0]
        if any(not np.array_equal(trace[0], initial) for trace in grid.values()):
            raise ValueError(f"Reset {seed} differs across commands")
        counts = Counter()
        for row in dispatch(grid, targets, initial):
            goal, region = row["goal"], row["choice"]
            alternative = 2 * goal + (1 - region)
            swapped = alternative in row["reached"]
            result = dict(eligible=1, own_arrival=row["own_arrival"], own_first=row["own_first"],
                          swapped_arrival=int(swapped), swapped_first=int(alternative in row["first"]),
                          own_only=int(row["own_arrival"] and not swapped),
                          swapped_only=int(swapped and not row["own_arrival"]),
                          blind_arrival=row["blind_arrival"], blind_first=row["blind_first"],
                          blind_draws=row["draws"],
                          miss_with_witness=int(not row["own_arrival"] and bool(row["reached"])))
            counts.update(result)
            by_occurrence.setdefault(f"{goal}:{region}", Counter()).update(result)
        totals.update(counts)
        by_seed[seed] = dict(start_sha256=signature, initial_position=initial.tolist(), **counts)
    return dict(packets=len(CONFIRMATION_SEEDS) * len(targets), commands_per_reset=2 * len(targets),
                pooled=totals, by_seed=by_seed, by_occurrence=by_occurrence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("goal", type=int, nargs="?", choices=range(16))
    parser.add_argument("seed", type=int, nargs="?", choices=[PARITY_SEED])
    args = parser.parse_args()
    if (args.goal is None) != (args.seed is None):
        parser.error("Provide both a goal and the parity reset, or neither")
    root = args.archive.resolve()
    target_panel = json.loads((root / "physical_panel.json").read_text())
    assert [row["goal"] for row in target_panel] == list(range(16))
    targets = [np.asarray([t["position"] for t in entry["targets"]]) for entry in target_panel]
    result = audit(root, targets) if args.goal is None else gate(root, args.goal, targets)
    print(json.dumps(result, indent=2))

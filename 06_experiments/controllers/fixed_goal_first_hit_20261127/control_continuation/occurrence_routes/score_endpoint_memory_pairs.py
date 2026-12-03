"""Measure paired gains and losses on the sealed all-landmark memory panel."""

import argparse
from collections import Counter
import json
from pathlib import Path

from endpoint_prospective import CONFIRMATION_SEEDS
from score_endpoint_memory import run as score_pair
from score_endpoint_memory_panel import MODES
from score_route_order import digest


DIAGNOSTIC = {(2, seed) for seed in range(847005, 847012)} | {(0, 847005), (13, 847005)}


def contrast(baseline, candidate):
    old, new = baseline["target_arrived"], candidate["target_arrived"]
    old_first = baseline["outcome"] == "intended_first"
    new_first = candidate["outcome"] == "intended_first"
    return dict(paired=1, gained_arrival=int(new and not old), lost_arrival=int(old and not new),
                gained_first=int(new_first and not old_first), lost_first=int(old_first and not new_first))


def run(root):
    primary = root / "endpoint_memory_panel.json"
    declared = json.loads(primary.read_text())
    assert declared["packets"] == 128 and declared["blind_draws_per_query"] == 32
    candidates = MODES[1:]
    total = {mode: Counter() for mode in candidates}
    previously_uninspected = {mode: Counter() for mode in candidates}
    by_seed = {}
    by_occurrence = {}
    for seed in CONFIRMATION_SEEDS:
        reset = {mode: Counter() for mode in candidates}
        for goal in range(16):
            packet = score_pair(root, goal, seed)
            rows = {(p["mode"], p["choice"]): p for p in packet["rows"]}
            for choice in (0, 1):
                baseline = rows[MODES[0], choice]
                eligible = baseline["outcome"] != "already_inside"
                occurrence = by_occurrence.setdefault(f"{goal}:{choice}", {mode: Counter() for mode in candidates})
                for mode in candidates:
                    candidate = rows[mode, choice]
                    assert eligible == (candidate["outcome"] != "already_inside")
                    if eligible:
                        values = contrast(baseline, candidate)
                        reset[mode].update(values)
                        occurrence[mode].update(values)
                        if (goal, seed) not in DIAGNOSTIC:
                            previously_uninspected[mode].update(values)
        by_seed[seed] = reset
        for mode, counts in reset.items():
            total[mode].update(counts)
    for mode in candidates:
        values = total[mode]
        candidate = declared["pooled"][mode]
        baseline = declared["pooled"][MODES[0]]
        assert values["paired"] == candidate["eligible"] == baseline["eligible"]
        assert values["gained_arrival"] - values["lost_arrival"] == candidate["own_arrival"] - baseline["own_arrival"]
        assert values["gained_first"] - values["lost_first"] == candidate["own_first"] - baseline["own_first"]
    return dict(source=digest(primary), pooled=total, previously_uninspected=previously_uninspected,
                by_seed=by_seed, by_occurrence=by_occurrence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

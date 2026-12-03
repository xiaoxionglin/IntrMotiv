"""Audit proximity and consecutive occupancy on the executed control panel."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from score_early_belief import run as score_pair
from score_route_order import read_packet


def longest_visit(distance, radius=200):
    inside = distance <= radius
    edges = np.flatnonzero(np.diff(np.r_[False, inside, False]))
    return int(np.diff(edges.reshape(-1, 2), axis=1).max(initial=0))


def outcome(trace, target):
    distance = np.linalg.norm(trace - target, axis=1)
    closest = distance.min()
    dwell = longest_visit(distance)
    return dict(within200=int(closest <= 200), within100=int(closest <= 100),
                within50=int(closest <= 50), dwell2=int(dwell >= 2), dwell5=int(dwell >= 5))


def audit(root):
    root = root.resolve()
    target_panel = json.loads((root / "physical_panel.json").read_text())
    points = [np.asarray([row["position"] for row in item["targets"]]) for item in target_panel]
    modes = ("belief_graph", "arrival_slack_graph", "arrival_events_graph")
    cases = {}
    for seed in range(847000, 847004):
        states = {m: {} for m in modes}
        for goal in range(len(points)):
            packet = score_pair(root, goal, seed, "arrival_events")
            assert packet["baseline_parity"]
            paths = read_packet(root / "arrival_events" / f"{goal}_{seed}", packet["binding"])
            for p in paths:
                states[p["mode"]][goal, p["choice"]] = np.asarray(p["position"])
        cases[seed] = {}
        for mode, grid in states.items():
            own, blind, swaps = Counter(), Counter(), Counter()
            eligible = 0
            initial = grid[0, 0][0]
            assert all(np.array_equal(trace[0], initial) for trace in grid.values())
            for (goal, choice), trace in grid.items():
                target = points[goal][choice]
                if (np.linalg.norm(initial - points[goal], axis=1) <= 200).any():
                    continue
                eligible += 1
                own.update(outcome(trace, target))
                swaps.update(outcome(grid[goal, 1 - choice], target))
                for trajectory in grid.values():
                    blind.update(outcome(trajectory, target))
            cases[seed][mode] = dict(eligible=eligible, own=own, swapped=swaps,
                                    blind_counts=blind, blind_dispatches=len(grid))
    return dict(packets=64, by_reset=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2))

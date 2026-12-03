"""Score a uniform goal-blind dispatch using authenticated executed trajectories."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from score_early_belief import run as score_pair
from score_route_order import read_packet


def outcome(positions, points, choice):
    enters = np.linalg.norm(positions[:, None] - np.asarray(points)[None], axis=-1) <= 200
    hits = [np.flatnonzero(enters[:, region]) for region in (choice, 1 - choice)]
    intended, rival = (rows[0] if len(rows) else np.inf for rows in hits)
    return bool(np.isfinite(intended)), bool(intended < rival)


def dispatch(grid, targets, initial):
    """The blind arm uniformly draws from every bank command, including the request."""
    commands = sorted(grid)
    result = []
    for (goal, choice), own in grid.items():
        points = targets[goal]
        if (np.linalg.norm(initial - points, axis=1) <= 200).any():
            continue
        own_arrival, own_first = outcome(own, points, choice)
        outcomes = [outcome(grid[command], points, choice) for command in commands]
        reached = [2 * g + c for (g, c), (hit, _) in zip(commands, outcomes, strict=True) if hit]
        first = [2 * g + c for (g, c), (_, hit) in zip(commands, outcomes, strict=True) if hit]
        result.append(dict(goal=goal, choice=choice, own_arrival=int(own_arrival), own_first=int(own_first),
                           blind_arrival=len(reached), blind_first=len(first), draws=len(commands),
                           reached=reached, first=first))
    return result



def select_command(request, training, commands):
    first = Counter(command for row in training for command in row["first"])
    arrival = Counter(command for row in training for command in row["reached"])
    return max(commands, key=lambda command: (first[command], arrival[command], command == request))


def leave_one_reset_out(reports, modes, commands):
    indexed = {seed: {mode: {2 * r["goal"] + r["choice"]: r for r in rows}
                      for mode, rows in arms.items()} for seed, arms in reports.items()}
    totals = {mode: Counter() for mode in modes}
    for seed, arms in indexed.items():
        for mode, rows in arms.items():
            for request, trial in rows.items():
                training = [other[mode][request] for other_seed, other in indexed.items()
                            if other_seed != seed and request in other[mode]]
                command = select_command(request, training, commands)
                trial["relabeled_command"] = command
                outcomes = dict(relabeled_arrival=int(command in trial["reached"]),
                                relabeled_first=int(command in trial["first"]),
                                miss_with_witness=int(not trial["own_arrival"] and bool(trial["reached"])))
                trial.update(outcomes)
                totals[mode].update(outcomes)
    return {mode: dict(outcomes) for mode, outcomes in totals.items()}

def audit(root):
    root = root.resolve()
    panel = json.loads((root / "physical_panel.json").read_text())
    targets = [np.asarray([t["position"] for t in entry["targets"]]) for entry in panel]
    modes = ("belief_graph", "arrival_slack_graph", "arrival_events_graph")
    reports = {}
    for seed in range(847000, 847004):
        traces = {mode: {} for mode in modes}
        initial = None
        for goal in range(16):
            packet = score_pair(root, goal, seed, "arrival_events")
            assert packet["baseline_parity"]
            paths = read_packet(root / "arrival_events" / f"{goal}_{seed}", packet["binding"])
            for p in paths:
                trace = np.asarray(p["position"])
                if initial is None:
                    initial = trace[0]
                if not np.array_equal(trace[0], initial):
                    raise ValueError(f"Reset {seed} differs across commands")
                traces[p["mode"]][goal, p["choice"]] = trace
        reports[seed] = {m: dispatch(paths, targets, initial) for m, paths in traces.items()}
    pooled = {}
    for mode in modes:
        rows = [r for seed in reports.values() for r in seed[mode]]
        totals = Counter()
        for row in rows:
            totals.update({k: row[k] for k in ("own_arrival", "own_first", "blind_arrival", "blind_first", "draws")})
        pooled[mode] = dict(trials=len(rows), **totals)
    readout = leave_one_reset_out(reports, modes, range(32))
    return dict(packets=64, commands_per_reset=32, pooled=pooled, relabeled=readout, by_seed=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), separators=(",", ":")))

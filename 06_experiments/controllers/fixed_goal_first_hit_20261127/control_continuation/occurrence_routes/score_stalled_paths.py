"""Measure repeated low-displacement commands before physical target entry."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from score_belief_control import run as seal_control
from score_route_order import read_packet


def stalls(path, stop, tolerance):
    positions = np.asarray(path["position"])
    n = len(positions) - 1
    actions = np.asarray(path["actions"][:n])
    fallback = np.asarray(path["pose_fallback"][:n])
    stalled = np.linalg.norm(np.diff(positions, axis=0), axis=1) <= tolerance
    assert len(actions) == len(fallback) == len(stalled)
    n = min(n, stop)
    counts = Counter(transitions=n, stalled=int(stalled[:n].sum()))
    run = 0
    for i in range(n):
        run = run + 1 if stalled[i] and i and actions[i] == actions[i-1] else int(stalled[i])
        if stalled[i]:
            source = "fallback" if fallback[i] else "graph"
            counts[f"{source}_stalled"] += 1
            if run >= 3:
                counts["repeat_after_two_stalls"] += 1
                counts[f"{source}_repeat_after_two_stalls"] += 1
                if run == 3:
                    counts["stall_runs"] += 1
            counts["longest_run"] = max(counts["longest_run"], run)
    return counts


def audit(root):
    root = root.resolve()
    rows = []
    for seed in range(847000, 847004):
        for goal in range(16):
            seal = seal_control(root, goal, seed)
            assert seal["oracle_parity"]
            paths = read_packet(root / "pose_belief" / f"{goal}_{seed}", seal["binding"])
            for p, score in zip(paths, seal["rows"], strict=True):
                choice = p["choice"]
                times = p["physical"]["times"]
                if 0 in times:
                    continue
                eventual = times[choice] is not None
                stop = times[choice] if eventual else len(p["actions"])
                rows.append(dict(seed=seed, goal=goal, choice=choice, mode=p["mode"],
                                 eventual_target=eventual, windows={
                                     str(tol): {name: stalls(p, limit, tol)
                                                for name, limit in (("first16", min(16, stop)),
                                                                    ("before_target", stop))}
                                     for tol in (1, 5)}))
    assert len(rows) == 372
    pooled = {}
    for row in rows:
        mode = pooled.setdefault(row["mode"], {})
        outcome = "arrival" if row["eventual_target"] else "miss"
        grouped = mode.setdefault(outcome, {})
        for tol, windows in row["windows"].items():
            for window, counts in windows.items():
                total = grouped.setdefault(tol, {}).setdefault(window, Counter())
                total.update({k: v for k, v in counts.items() if k != "longest_run"})
                total["paths"] += 1
                total["paths_with_stall_run"] += int(counts["stall_runs"] > 0)
                total["longest_run"] = max(total["longest_run"], counts["longest_run"])
    return dict(packets=64, pooled=pooled, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), separators=(",", ":")))

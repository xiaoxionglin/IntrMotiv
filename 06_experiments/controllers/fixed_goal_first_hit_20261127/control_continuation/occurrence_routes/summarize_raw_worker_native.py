"""Score matched dynamic worker selection on registered DMLab control trials."""

import argparse
from collections import Counter
import json
from pathlib import Path

from score_route_order import digest


def outcomes(times, choice):
    target, rival = times[choice], times[1 - choice]
    return target is not None, target is not None and (rival is None or target < rival)


def run(root):
    folder = root / "raw_worker_native_r1"
    release = digest(folder.with_suffix(".sha256"))
    sources = [(0, 847004), (2, 847004), (2, 847005), (13, 847004)]
    trials = {}
    provenance = {}
    for goal, seed in sources:
        name = f"report_{goal}_{seed}.json"
        payload = json.loads((folder / name).read_text())
        assert payload["release"] == release
        provenance[name] = digest(folder / name)
        for row in payload["rows"]:
            assert row["goal"] == goal
            key = row["goal"], row["seed"], row["choice"]
            assert key not in trials
            trials[key] = row
    assert set(trials) == {(g, s, c) for g in (0, 2, 13) for s in range(847004, 847008) for c in (0, 1)}
    by_goal = {g: Counter() for g in (0, 2, 13)}
    for (goal, _, choice), row in trials.items():
        by_goal[goal]["trials"] += 1
        if row["dynamic"]["already_inside"]:
            by_goal[goal]["ineligible_at_start"] += 1
            continue
        by_goal[goal].update(eligible=1, switches=row["switches"])
        paths = {
            "dynamic": row["dynamic"]["times"],
            "static": row["rows"][row["static_worker"]],
            "replay": row["rows"]["replay_memory_graph"],
        }
        reached = {name: outcomes(times, choice) for name, times in paths.items()}
        for name, (arrival, first) in reached.items():
            by_goal[goal].update({f"{name}_arrival": int(arrival), f"{name}_first": int(first)})
        for reference in ("static", "replay"):
            got, lost = reached["dynamic"][0], reached[reference][0]
            by_goal[goal].update({f"dynamic_gain_vs_{reference}": int(got and not lost),
                                  f"dynamic_loss_vs_{reference}": int(lost and not got)})
    pooled = Counter()
    for result in by_goal.values():
        pooled.update(result)
    return dict(release=release, provenance=provenance, pooled=pooled, by_goal=by_goal, rows=list(trials.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

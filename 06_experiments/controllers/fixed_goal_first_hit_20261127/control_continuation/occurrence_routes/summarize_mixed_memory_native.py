"""Score the two counterbalanced DMLab memories on the full matched diagnostic."""

import argparse
from collections import Counter
import json
from pathlib import Path

from score_route_order import digest


def outcomes(times, choice):
    target, rival = times[choice], times[1 - choice]
    return target is not None, target is not None and (rival is None or target < rival)


def run(root):
    folder = root / "mixed_memory_native_r1"
    release = digest(folder.with_suffix(".sha256"))
    sources = [(0, 847004), (2, 847004), (2, 847005), (13, 847004)]
    trials, provenance = {}, {}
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
        counts = by_goal[goal]
        counts["trials"] += 1
        replay = row["outcomes"]["replay"]["physical"]
        if replay["already_inside"]:
            counts["ineligible_at_start"] += 1
            continue
        counts["eligible"] += 1
        reference = outcomes(replay["times"], choice)[0]
        paths = {name: p["physical"]["times"] for name, p in row["outcomes"].items()}
        paths["uniform"] = row["sealed"]["uniform_memory_graph"]
        for name, times in paths.items():
            arrived, first = outcomes(times, choice)
            counts.update({f"{name}_arrival": int(arrived), f"{name}_first": int(first),
                           f"{name}_gain_vs_replay": int(arrived and not reference),
                           f"{name}_loss_vs_replay": int(reference and not arrived)})
    pooled = Counter()
    for result in by_goal.values():
        pooled.update(result)
    return dict(release=release, provenance=provenance, pooled=pooled, by_goal=by_goal, rows=list(trials.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

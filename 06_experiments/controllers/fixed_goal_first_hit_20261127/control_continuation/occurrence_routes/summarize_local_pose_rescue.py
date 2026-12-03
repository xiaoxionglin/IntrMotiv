"""Validate the complete native local-pose intervention against its sealed miss cohort."""

import argparse
from collections import Counter
import json
from pathlib import Path

from score_route_order import digest


def run(root):
    folder = root / "local_pose_rescue_native_r1"
    cohort = root / "endpoint_memory_native_r1/miss_score.json"
    release = digest(folder.with_suffix(".sha256"))
    sealed = json.loads(cohort.read_text())
    cases = {(row["goal"], row["seed"], row["choice"]) for row in sealed["failures"]
             if min(w["minimum"] for w in row["own"]) <= 300}
    tracked = {}
    for goal, seed in sorted({(g, s) for g, s, _ in cases}):
        record = json.loads((folder / f"report_{goal}_{seed}.json").read_text())
        assert record["release"] == release and record["cohort"] == digest(cohort)
        assert record["source"] == digest(root / "endpoint_memory" / f"{goal}_{seed}/paths.json")
        for row in record["rows"]:
            key = row["goal"], row["seed"], row["choice"]
            assert key not in tracked
            tracked[key] = row
    assert set(tracked) == cases
    pooled = Counter()
    for (_, _, choice), row in tracked.items():
        assert row["original_times"][choice] is None
        assert sum(row["status"].values()) == 128 - row["trigger"]
        truth = row["physical"]
        pooled.update(trials=1, with_budget=int(row["trigger"] < 128),
                      arrived=int(truth["times"][choice] is not None), first=int(truth["first"] == choice))
        pooled.update(row["status"])
    return dict(release=release, cohort=digest(cohort), pooled=pooled, rows=list(tracked.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

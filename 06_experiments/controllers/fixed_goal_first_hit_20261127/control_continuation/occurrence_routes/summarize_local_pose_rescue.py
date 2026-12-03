"""Validate the complete native local-pose intervention against its sealed miss cohort."""

import argparse
from collections import Counter
import json
from pathlib import Path

from score_local_pose_rescue import release_name
from score_route_order import digest


def run(root, *, union=False, transport=False, refine=False, relative=False, visual=None):
    name = release_name(union, transport, refine, relative, visual)
    relative = relative or visual in ("relative", "posterior", "repeat", "missing")
    folder = root / name
    cohort = root / "endpoint_memory_native_r1/miss_score.json"
    release = digest(folder.with_suffix(".sha256"))
    sealed = json.loads(cohort.read_text())
    cases = {(row["goal"], row["seed"], row["choice"]) for row in sealed["failures"]
             if min(w["minimum"] for w in row["own"]) <= 300}
    tracked = {}
    for goal, seed in sorted({(g, s) for g, s, _ in cases}):
        prefix = "baseline" if visual == "baseline" else "report"
        record = json.loads((folder / f"{prefix}_{goal}_{seed}.json").read_text())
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
        if relative:
            assert 0 <= row["relative_actions"] <= row["status"].get("absent", 0) + row["status"].get("no_route", 0)
            pooled.update(relative_actions=row["relative_actions"])
    report = dict(release=release, cohort=digest(cohort), pooled=pooled, rows=list(tracked.values()))
    if union or transport or refine or relative:
        baseline_name = release_name(transport or refine or relative, False, visual="baseline" if visual else None)
        baseline_path = root / baseline_name / ("baseline.json" if visual else "summary.json")
        baseline = json.loads(baseline_path.read_text())
        assert baseline["cohort"] == digest(cohort)
        assert baseline["release"] == digest(root / f"{baseline_name}.sha256")
        comparisons = Counter()
        for old in baseline["rows"]:
            choice = old["choice"]
            new = tracked[old["goal"], old["seed"], choice]
            assert (new["trigger"], new["worker"], new["original_times"]) == (
                old["trigger"], old["worker"], old["original_times"])
            if visual and not new["relative_actions"]:
                assert new["actions_sha256"] == old["actions_sha256"]
                assert new["physical"] == old["physical"]
            old_hit = old["physical"]["times"][choice] is not None
            new_hit = new["physical"]["times"][choice] is not None
            comparisons.update(gained=int(new_hit and not old_hit), lost=int(old_hit and not new_hit))
        assert comparisons["gained"] - comparisons["lost"] == pooled["arrived"] - baseline["pooled"]["arrived"]
        report.update(baseline=digest(baseline_path), paired=comparisons)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--union", action="store_true")
    variant.add_argument("--transport", action="store_true")
    variant.add_argument("--refine", action="store_true")
    variant.add_argument("--relative", action="store_true")
    variant.add_argument("--visual", choices=("baseline", "relative", "posterior", "repeat", "missing"))
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve(), union=args.union, transport=args.transport,
                         refine=args.refine, relative=args.relative, visual=args.visual), indent=2))

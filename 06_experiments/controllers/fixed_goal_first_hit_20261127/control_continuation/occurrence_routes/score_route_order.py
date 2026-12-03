"""Audit predicted and executed physical order on identical native starts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from rollout import arrival

MODES = ("physical", "target_first")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_packet(folder, expected=None):
    path = folder / "paths.json"
    receipt = json.loads((folder / "receipt.json").read_text())
    if receipt["files"] != {"paths.json": digest(path)}:
        raise ValueError(f"Unverified trajectory {folder}")
    if expected is not None and receipt["binding"] != expected:
        raise ValueError(f"Wrong trajectory binding {folder}")
    return json.loads(path.read_text())


def score_path(path, points):
    actual = arrival(path, points)
    assert actual == path["physical"]
    events = path["retrievals"]
    assert events and events[0]["step"] == 0
    steps = [e["step"] for e in events]
    assert steps == sorted(set(steps)) and steps[-1] < len(path["actions"])
    first = actual["first"]
    if actual["already_inside"]:
        outcome = "already_inside"
        origin_of_entry = None
    elif first is None:
        outcome = "neither"
        origin_of_entry = None
    else:
        outcome = "target" if first == path["choice"] else "rival"
        entered = actual["times"][first]
        # Position at decision t is caused by action t-1.
        origin_of_entry = next(e["predicted"] for e in reversed(events) if e["step"] < entered)
    return dict(first_lookup=events[0]["predicted"], actual=outcome,
                lookup_before_entry=origin_of_entry, counts=dict(Counter(e["predicted"] for e in events)),
                target_arrived=actual["times"][path["choice"]] is not None)


def run(root, goal, seeds):
    panel = root / "physical_panel.json"
    entry = json.loads(panel.read_text())[goal]
    points = [t["position"] for t in entry["targets"]]
    result = []
    release = root.parent / "membership_prospective_all_20261201_r1/release.sha256"
    binding = [digest(root / "route_order.sha256"), digest(panel), digest(release), goal]
    prior_binding = [digest(root / "execution.sha256"), *binding[1:]]
    for seed in seeds:
        packet = root / "route_order" / f"{goal}_{seed}"
        paths = read_packet(packet, [*binding, seed])
        prior = read_packet(root / "execution" / f"{goal}_{seed}", [*prior_binding, seed])
        assert [(p["mode"], p["choice"]) for p in paths] == [(m, c) for m in MODES for c in (0, 1)]
        for base, reference in zip(paths[:2], prior[-2:]):
            assert all(base[k] == reference[k] for k in (
                "mode", "choice", "actions", "winners", "position", "physical", "native_done"))
        result.append(dict(goal=goal, seed=seed, paths=[
            dict(mode=p["mode"], choice=p["choice"], **score_path(p, points)) for p in paths
        ]))
    return result


def summarize(rows):
    results = {}
    for mode in MODES:
        paths = [p for row in rows for p in row["paths"] if p["mode"] == mode]
        eligible = [p for p in paths if p["actual"] != "already_inside"]
        results[mode] = dict(
            intended_first=sum(p["actual"] == "target" for p in eligible),
            rival_first=sum(p["actual"] == "rival" for p in eligible),
            no_region=sum(p["actual"] == "neither" for p in eligible),
            intended_arrivals=sum(p["target_arrived"] for p in eligible),
            initially_inside=len(paths) - len(eligible),
            first_lookup=dict(Counter(p["first_lookup"] for p in eligible)),
            target_plan_outcomes=dict(Counter(
                p["actual"] for p in eligible if p["first_lookup"] == "target")),
            rival_entries_by_last_plan=dict(Counter(
                p["lookup_before_entry"] for p in eligible if p["actual"] == "rival")),
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("goal", choices=[str(g) for g in range(16)] + ["all"])
    parser.add_argument("seeds", type=int, nargs="+")
    args = parser.parse_args()
    goals = range(16) if args.goal == "all" else [int(args.goal)]
    rows = [r for g in goals for r in run(args.root, g, args.seeds)]
    print(json.dumps(dict(rows=rows, summary=summarize(rows)), indent=2))

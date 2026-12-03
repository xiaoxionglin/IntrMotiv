"""Audit whether the matched exploration supplements improve first arrival."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import numpy as np

from rollout import arrival
from score_route_order import digest, read_packet

MODES = ("base_graph", "uniform_graph", "targeted_graph")


def summarize_command(path, points):
    physical = arrival(path, points)
    assert physical == path["physical"]
    actions, fallback = path["actions"], path["pose_fallback"]
    assert len(actions) == len(fallback)
    assert len(actions) == 128 or path["native_done"]
    first = physical["first"]
    if physical["already_inside"]:
        outcome = "already_inside"
    elif first is None:
        outcome = "neither"
    else:
        outcome = "intended_first" if first == path["choice"] else "rival_first"
    entry = physical["times"][first] if first is not None else None
    trace = fallback[:entry]
    return dict(outcome=outcome, target_arrived=physical["times"][path["choice"]] is not None,
                decisions_before_first=len(trace), graph_before_first=len(trace) - sum(trace),
                entry_action=("fallback" if fallback[entry - 1] else "graph") if entry else None)


def run(root, goals, replicas):
    panel = root / "physical_panel.json"
    commands = json.loads(panel.read_text())
    release = root.parent / "membership_prospective_all_20261201_r1/release.sha256"
    branch = root.parent / "occurrence_branches_20261203_r1"
    binding = [digest(root / "branch_control.sha256"), digest(panel), digest(release)]
    arms = [(m, c) for m in MODES for c in (0, 1)]
    rows = []
    for replica in replicas:
        receipt = digest(branch / f"replica_{replica}/receipt.json")
        seed = 847000 + replica
        for g in goals:
            targets = commands[g]["targets"]
            points = [t["position"] for t in targets]
            folder = root / "branch_control" / f"{replica}_{g}_{seed}"
            paths = read_packet(folder, [*binding, g, seed, replica, receipt])
            assert [(p["mode"], p["choice"]) for p in paths] == arms
            assert len({tuple(p["position"][0]) for p in paths}) == 1
            base = [p["actions"] for p in paths[:2]]
            rows.append(dict(goal=g, replica=replica, seed=seed, paths=[
                dict(mode=p["mode"], choice=p["choice"], changed_from_base=p["actions"] != base[p["choice"]],
                     arrival_times=p["physical"]["times"], **summarize_command(p, points)) for p in paths
            ]))
    return rows


def metrics(rows, mode):
    paths = [p for row in rows for p in row["paths"] if p["mode"] == mode]
    eligible = [p for p in paths if p["outcome"] != "already_inside"]
    outcomes = Counter(p["outcome"] for p in eligible)
    arrivals = Counter(p["entry_action"] for p in eligible if p["outcome"] == "intended_first")
    return dict(eligible=len(eligible), initially_inside=len(paths) - len(eligible),
                intended_first=outcomes["intended_first"], rival_first=outcomes["rival_first"],
                neither=outcomes["neither"], target_arrivals=sum(p["target_arrived"] for p in eligible),
                changed_from_base=sum(p["changed_from_base"] for p in eligible),
                graph_before_first=sum(p["graph_before_first"] for p in eligible),
                decisions_before_first=sum(p["decisions_before_first"] for p in eligible),
                intended_entry_actions=dict(arrivals))


def summarize(rows, replicas):
    all_modes = {mode: metrics(rows, mode) for mode in MODES}
    by_replica = [{mode: metrics([r for r in rows if r["replica"] == i], mode) for mode in MODES}
                  for i in replicas]
    contrast = {}
    for other in ("base_graph", "uniform_graph"):
        estimates = []
        for x in by_replica:
            a, b = x["targeted_graph"], x[other]
            assert a["eligible"] == b["eligible"]
            estimates.append((a["intended_first"] - a["rival_first"]
                              - b["intended_first"] + b["rival_first"], a["eligible"]))
        values = [sum(estimates[i][0] for i in draw) / sum(estimates[i][1] for i in draw)
                  for draw in itertools.product(range(len(estimates)), repeat=len(estimates))
                  if sum(estimates[i][1] for i in draw)]
        contrast[other] = dict(
            intended_minus_rival_gain=sum(a for a, _ in estimates) / max(1, sum(n for _, n in estimates)),
            whole_replica_interval=np.quantile(values, [.025, .975]).tolist() if len(replicas) > 1 and values else None,
        )
    return dict(rows=rows, pooled=all_modes, by_replica=by_replica, targeted_contrasts=contrast)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    goals, replicas = ([0], [0]) if args.preflight_only else (range(16), range(4))
    print(json.dumps(summarize(run(args.root, goals, replicas), replicas), indent=2))

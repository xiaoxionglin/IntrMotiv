"""Select goal-reaching prefixes from previously executed routes at a single matched start."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
GOALS = tuple(range(16))


def select(routes, source, criterion):
    targets = [g for g in GOALS if g != source]
    chosen = {}
    for goal in targets:
        options = []
        for row in routes:
            times = row["first_winner_times"]
            time = times[goal]
            if time is None:
                continue
            before = [g for g in targets if times[g] is not None and times[g] < time]
            rank = (len(before),time) if criterion == "fewest_rivals" else (time,len(before))
            options.append((rank, row["policy"], row["goal"], before))
        if options:
            rank, policy, command, before = min(options)
            chosen[goal] = dict(policy=policy, original_command=command,
                                hit=rank[1] if criterion=="fewest_rivals" else rank[0], prior=before)
    if len(chosen) == len(targets):
        for g in targets:
            chosen[g]["net_order_count"] = sum(int(c not in chosen[g]["prior"]) - int(g in chosen[c]["prior"])
                                               for c in targets if c != g)
        predicted = len(targets)*(len(targets)-1) - 2*sum(len(v["prior"]) for v in chosen.values())
        if sum(v["net_order_count"] for v in chosen.values()) != predicted:
            raise ValueError("Explicit goal intervention and route-choice identity disagree")
    return chosen


def audit(records):
    groups = defaultdict(list)
    for row in records:
        times = row["first_winner_times"]
        known = [t for t in times if t is not None]
        if (len(times) != 16 or times[row["source"]] != 0 or len(set(known)) != len(known)
                or min(known) < 0 or max(known) > row["elapsed"]):
            raise ValueError("Different detector, ambiguous time or invalid horizon")
        groups[row["source"],row["repeat"]].append(row)
    output = {}
    for rule in ("fewest_rivals","fastest"):
        selections = []
        complete = 0
        for (s,r), paths in sorted(groups.items()):
            if len({(p["policy"],p["goal"]) for p in paths}) != len(paths):
                raise ValueError("Duplicate command trajectory")
            chosen = select(paths,s,rule)
            complete += len(chosen)==15
            selections.extend(dict(source=s,repeat=r,goal=g,**v) for g,v in chosen.items())
        def metrics(rows):
            times = [row["hit"] for row in rows]
            order = [v["net_order_count"] for v in rows if "net_order_count" in v]
            return dict(witnessed=len(rows), order_comparisons=len(order)*14,
                        paired_first=sum(order)/(len(order)*14) if order else None,
                        mean_witness_time=sum(times)/len(times) if times else None)
        overall=metrics(selections)
        by_goal={}
        for g in GOALS:
            eligible=sum(s != g for s,_ in groups)
            by_goal[g]=dict(eligible=eligible, **metrics([row for row in selections if row["goal"] == g]))
        output[rule]=dict(complete_starts=complete, starts=len(groups), eligible=len(groups)*15,
                          **overall, by_goal=by_goal, selections=selections)
    return output


def historical_records(path):
    sys.path.insert(0, str(HERE.parents[1]))
    from historical_prefix.archive import load_archive
    _, paths, _ = load_archive(path)
    records = []
    for p in paths:
        code=np.where(p["dg"].max(axis=1)>0, p["dg"].argmax(axis=1), -1)
        first=[None]*16
        for t,g in enumerate(code):
            if g>=0 and first[g] is None:
                first[g]=t
        records.append(dict(source=p["source"], repeat=p["repeat"], policy=p["policy"], goal=p["command"],
                            elapsed=p["elapsed"], first_winner_times=first))
    return records


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--historical",action="store_true")
    args=p.parse_args()
    if args.historical:
        rows=historical_records(args.input)
        cohorts={"historical":rows}
    else:
        obj=json.loads(args.input.read_text())
        if obj["schema"]!="intrmotiv/bound-fresh-requests/v1":
            raise ValueError("Require authenticated target-indexed native command records")
        rows=obj["rows"]
        cohorts={obj["cohort"]:rows}
        if obj["cohort"]!="pilot":
            pilot_seed={r["seed"] for r in rows if (r["source"],r["repeat"]) in ((0,0),(8,0))}
            cohorts["seed_disjoint"]=[r for r in rows if r["seed"] not in pilot_seed]
    result=dict(input_sha256=sha256(args.input.read_bytes()).hexdigest(),cohorts={k:audit(v) for k,v in cohorts.items()})
    args.output.write_text(json.dumps(result, separators=(",",":"),allow_nan=False)+"\n")

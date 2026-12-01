"""Measure witnessed options one action away from a familiar reset."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import numpy as np
from fit import digest, load_tapes
from routes import Anchor


def score(anchor, policy, horizon):
    commands = set(range(anchor.goals)) - {anchor.source}
    times = {}
    unknown = 0
    for goal in sorted(commands):
        route = anchor.routes.get(goal, anchor.blind) if policy == "select" else anchor.blind
        times[goal] = {}
        for step, winner in enumerate(route.winners[:horizon], 1):
            times[goal].setdefault(int(winner), step)
            if winner == goal:
                break
        if goal not in times[goal] and len(route.actions) < horizon:
            unknown += 1
    if unknown:
        raise ValueError("Partial suffix needs censor bounds before scoring")
    order = []
    for g in commands:
        for h in commands - {g}:
            def first(path):
                return int(path.get(g,horizon+1) < path.get(h,horizon+1))
            order.append(first(times[g])-first(times[h]))
    return dict(requests=len(commands), hits=sum(g in times[g] for g in commands),
                decisions=sum(times[g].get(g,horizon) for g in commands),
                order_numerator=sum(order), order_denominator=len(order))


def run(folder):
    packets, hashes = load_tapes(folder)
    by_root = defaultdict(list)
    by_origin = defaultdict(list)
    for p in packets:
        if len(p["actions"]) != 256 or p["unknown_terminal"]:
            raise ValueError("Expected complete 256-decision calibration tape")
        by_root[p["block"]].append(p)
        by_origin[bytes(p["key"][1])].append(p)
    results = []
    for block, bank in sorted(by_root.items()):
        for action in range(5):
            direct = [p for p in bank if int(p["actions"][0]) == action]
            row = dict(block=block,action=action,calibrations=len(direct))
            if direct:
                keys = {bytes(p["key"][1]) for p in direct}
                if len(keys) != 1:
                    raise ValueError("Identical start and move led to different keys")
                data = by_origin[next(iter(keys))]
                sources = {int(p["winner"][1]) for p in data}
                if len(sources) != 1:
                    raise ValueError("A recognized origin has ambiguous landmark identity")
                anchor = Anchor(sources.pop())
                for p in data:
                    anchor.observe(p["actions"][1:],p["winner"][2:])
                row.update(source=anchor.source, tapes=len(data), missing=anchor.missing,
                           select=score(anchor,"select",255), blind=score(anchor,"blind",255))
            results.append(row)
    if len(results) != 80:
        raise ValueError("Incomplete perturbation accounting")
    return dict(input_release=digest(folder/"release.sha256"), tapes=hashes, rows=results)

if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),separators=(",",":"),allow_nan=False))

"""Audit matched command panels and estimate paired effects across complete starts."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from revisit_control.score import aggregate, metrics

GOALS = range(16)
HORIZON = 256


def read_packet(path):
    path = Path(path)
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == ".gz" else data)


def validate(row, expected_start):
    source, seed = expected_start
    command = row["command"]
    times = row["times"]
    elapsed = row["elapsed"]
    if (row["source"], row["seed"]) != (source, seed) or not row["issued"]:
        raise ValueError("Command not issued from its registered start")
    if len(times) != len(GOALS) or times[source] != 0 or times.count(0) != 1:
        raise ValueError("Initial landmark differs from registered source")
    observed = [t for t in times if t is not None]
    if (not 0 <= elapsed <= HORIZON or any(not isinstance(t, int) or not 0 <= t <= elapsed for t in observed)
            or len(set(observed)) != len(observed)):
        raise ValueError("Invalid DG winner timing")
    hit = times[command]
    if hit is not None and hit != elapsed:
        raise ValueError("Native command should stop on its first arrival")
    if hit is None and not row["censored"] and elapsed != HORIZON:
        raise ValueError("Unexplained early stop")
    if row.get("steps", elapsed) != elapsed:
        raise ValueError("Trajectory and event clocks differ")


def panel_rows(records, starts, names):
    rows = {name: {b: {} for b in starts} for name in names}
    for r in records:
        b, name, g = r["block"], r["policy"], r["command"]
        if b not in starts or name not in rows:
            continue
        if g not in GOALS or g in rows[name][b]:
            raise ValueError("Unexpected or duplicate command")
        validate(r, starts[b])
        rows[name][b][g] = r
    for blocks in rows.values():
        for panel in blocks.values():
            if set(panel) != set(GOALS):
                raise ValueError("Missing commands in matched panel")
    return rows


def each_policy(block_rows):
    results = []
    for b, panel in block_rows.items():
        for r in metrics(list(panel.values()), HORIZON):
            own = panel[r["goal"]]
            r["block"] = b
            r["arrival"] = [int(r["hit"]), int(r["hit"] or r["uncertain"])]
            r["duration"] = [own["elapsed"] if r["uncertain"] else r["time"], r["time"]]
            for key in ("retrievals", "fallbacks", "elapsed"):
                r[key] = own.get(key)
            results.append(r)
    return results


def bounds_estimate(deltas, sampled):
    boot = deltas[sampled].mean(axis=1)
    return dict(bounds=deltas.mean(axis=0).tolist(),
                ci95=[float(np.quantile(boot[:,0], 0.025)),float(np.quantile(boot[:,1], 0.975))])


def paired(candidate, control, draws=20000):
    """Preserve all requested goals within each resampled start."""
    def grouped(rows):
        by = {}
        for r in sorted(rows, key=lambda x:(x["block"],x["goal"])):
            by.setdefault(r["block"], []).append(r)
        return by
    left, right = grouped(candidate), grouped(control)
    if left.keys() != right.keys():
        raise ValueError("Unmatched starts")
    chosen = np.random.default_rng(20261202).integers(len(left), size=(draws,len(left)))
    crossed = dict(both_hit=0,candidate_only=0,control_only=0,both_missed=0,unresolved=0)
    deltas = {key:[] for key in ("arrival","order","duration")}
    for b in left:
        a, c = left[b], right[b]
        if [r["goal"] for r in a] != [r["goal"] for r in c]:
            raise ValueError("Unmatched commands")
        for x,y in zip(a,c):
            if x["uncertain"] or y["uncertain"]:
                crossed["unresolved"] += 1
            else:
                key = (("both_hit" if y["hit"] else "candidate_only") if x["hit"] else
                       ("control_only" if y["hit"] else "both_missed"))
                crossed[key] += 1
        for key in deltas:
            a_mean = np.mean([r[key] for r in a],axis=0)
            c_mean = np.mean([r[key] for r in c],axis=0)
            deltas[key].append(a_mean - c_mean[::-1])
    return dict(discordance=crossed,
                arrival_pp=bounds_estimate(100*np.asarray(deltas["arrival"]),chosen),
                order_pp=bounds_estimate(100*np.asarray(deltas["order"]),chosen),
                decisions=bounds_estimate(np.asarray(deltas["duration"]),chosen))


def trace_totals(rows):
    out = {}
    for label,group in (("hit",[x for x in rows if x["hit"]]),
                        ("miss",[x for x in rows if not x["hit"] and not x["uncertain"]])):
        out[label] = dict(requests=len(group), **{
            k:sum(x[k] for x in group) if all(x[k] is not None for x in group) else None
            for k in ("elapsed","retrievals","fallbacks")})
    return out


def summarize(records, starts, candidate, controls, draws=20000):
    panels = panel_rows(records, starts, [candidate, *controls])
    results = {name:each_policy(blocks) for name,blocks in panels.items()}
    def summary(v):
        return dict(all=aggregate(v), by_goal={g:aggregate([x for x in v if x["goal"]==g])
                                               for g in GOALS if any(x["goal"]==g for x in v)},
                    dg4_trace=trace_totals([x for x in v if x["goal"]==4]))
    contrasts = {}
    for name in controls:
        a, c = results[candidate], results[name]
        contrasts[name] = dict(all=paired(a,c,draws), by_goal={
            g:paired([r for r in a if r["goal"]==g],[r for r in c if r["goal"]==g],draws)
            for g in GOALS if any(r["goal"]==g for r in a)})
    return dict(starts=len(starts), initial_requests_per_policy=len(starts),
                policies={name:summary(v) for name,v in results.items()}, paired=contrasts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packets", nargs="+", type=Path)
    p.add_argument("--blocks", nargs=2, type=int, default=(16,32), metavar=("FIRST","STOP"))
    p.add_argument("--candidate", default="failure_repair")
    p.add_argument("--controls", nargs="+", default=("transfer_ordered","transfer_blind"))
    args = p.parse_args()
    prior = read_packet(HERE.parent/"native/independent_resets/outcomes.json.gz")
    starts = {}
    for b in range(*args.blocks):
        identities = {(r["source"],r["seed"]) for r in prior[str(b)] if r["issued"]}
        if len(identities)!=1:
            raise ValueError("No unique registered start")
        starts[b] = identities.pop()
    data = [read_packet(path) for path in args.packets]
    atlases = {x.get("atlas_sha256") for x in data}
    if len(atlases)!=1 or None in atlases:
        raise ValueError("Unmatched or missing physical atlas")
    print(json.dumps(summarize([r for x in data for r in x["records"]],starts,
                               args.candidate,args.controls),indent=2,allow_nan=False))

"""Score all matched uniform suffixes, including physical terminal and archive uncertainty."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from worker import DONOR_SHA, HORIZON, STARTS_RECEIPT_SHA, STARTS_SHA, TABLE_SHA, digest, load_starts, read


HERE = Path(__file__).resolve().parent


def case(seed, start, goal, event, hit_time=None, earliest_unknown=1):
    if event == "hit":
        bounds = (hit_time, hit_time)
    elif event == "miss":
        bounds = (HORIZON, HORIZON)
    else:
        bounds = (min(earliest_unknown,HORIZON), HORIZON)
    return dict(seed=seed, source=start["source"], repeat=start["repeat"], start_t=len(start["prefix"]),
                goal=goal, event=event, first_time=hit_time, restricted_time_lower=bounds[0],
                restricted_time_upper=bounds[1])


def first_discovery(bank, scans):
    """First-hit times before first discovery are exact; no assumptions about subsequent returns."""
    previous = Counter()
    records = []
    for seed, group in sorted(bank.items()):
        first = {start["source"]:len(start["prefix"]) for start in group}
        # scan_seed inspects 0..decisions-1, with the final anchor additionally inspected at early exit.
        last = max(scans[seed]-1, max(first.values()))
        for start in group:
            t = len(start["prefix"])
            for g in range(16):
                if g == start["source"]:
                    continue
                if g in first and first[g] > t:
                    delay = first[g]-t
                    records.append(case(seed,start,g,"hit",delay) if delay <= HORIZON
                                   else case(seed,start,g,"miss"))
                elif g not in first and previous[g] < 3:
                    end = last-t
                    records.append(case(seed,start,g,"miss") if end >= HORIZON
                                   else case(seed,start,g,"unknown",earliest_unknown=end+1))
                else:
                    records.append(case(seed,start,g,"unknown"))
        previous.update(first.keys())
    return records


def score_suffix(seed, start, sequence, physical_terminal):
    """A positive winner at t+H is eligible. An unavailable terminal observation is never a miss."""
    offset = len(start["prefix"])
    if sequence[offset] != start["source"]:
        raise ValueError("Start winner changed")
    suffix = sequence[offset+1:offset+HORIZON+1]
    if len(suffix) < HORIZON and not physical_terminal:
        raise ValueError("Incomplete nonterminal native suffix")
    records = []
    for g in range(16):
        if g == start["source"]:
            continue
        if g in suffix:
            item = case(seed,start,g,"hit",suffix.index(g)+1)
        elif len(suffix) == HORIZON:
            item = case(seed,start,g,"miss")
        else:
            item = case(seed,start,g,"unknown",earliest_unknown=len(suffix)+1)
        records.append(item)
    return records


def score_native(root, bank, scans):
    receipt = read(root/"receipt.json")
    data = read(root/"episodes.json")
    binding = [read(HERE/"release.json")["manifest_sha256"],TABLE_SHA,STARTS_RECEIPT_SHA,STARTS_SHA,DONOR_SHA]
    if (receipt["files"] != {"episodes.json":digest(root/"episodes.json")} or receipt["binding"] != binding
            or data["binding"] != binding or data["prefix_checks"] != 48
            or data["discovery_decisions"] != {str(k):v for k,v in scans.items()}):
        raise ValueError("Uniform result does not bind the declared release and start bank")
    episodes = data["episodes"]
    if sorted(b["seed"] for b in episodes) != sorted(bank):
        raise ValueError("Wrong seed roster")
    records, witnesses = [], {}
    for ep in episodes:
        seed = ep["seed"]
        group = bank[seed]
        anchors = sorted([s["source"],s["repeat"],len(s["prefix"])] for s in group)
        if (sorted(ep["checked"]) != anchors or ep["horizon"] != HORIZON
                or ep["max_decisions"] != max(x[2] for x in anchors)+HORIZON):
            raise ValueError("Incomplete native start and timing audit")
        actions, obs = ep["actions"], ep["observations"]
        terminal = ep["physical_terminal"]
        rng = np.random.default_rng(seed)
        if (actions != [int(rng.integers(5)) for _ in actions] or len(obs) != len(actions)+1-int(terminal)
                or len(actions) > ep["max_decisions"] or (not terminal and len(actions) != ep["max_decisions"])):
            raise ValueError("Native stream not aligned to original RNG or horizon")
        dg = np.asarray([s["dg"] for s in obs],dtype=np.float32)
        if dg.shape != (len(obs),16) or not np.isfinite(dg).all():
            raise ValueError("Nonfinite or incomplete DG stream")
        winners = [int(np.argmax(x)) if x.max()>0 else None for x in dg]
        if winners != [s["winner"] for s in obs]:
            raise ValueError("Mismatch with canonical positive DG winner")
        for s in group:
            at = len(s["prefix"])
            pose = np.concatenate([s["signature"][n].numpy().ravel() for n in ("__position","__rotation")])
            if (actions[:at] != s["prefix"] or winners.index(s["source"]) != at
                    or not np.array_equal(pose,obs[at]["pose"])):
                raise ValueError("First discovery, action history or pose changed")
            row = score_suffix(seed,s,winners,terminal)
            records.extend(row)
            # A third command may terminate before either rival; first-appearance order itself cannot reverse.
            observed = [min((a["first_time"] or HORIZON+1), HORIZON+1) for a in sorted(row,key=lambda r:r["goal"])]
            n_one = sum(any(t >= min(tg,tc) for j,t in enumerate(observed) if j not in (g,c))
                        and min(tg,tc) <= HORIZON
                        for g,tg in enumerate(observed) for c,tc in enumerate(observed) if g<c)
            witnesses[s["source"],s["repeat"]] = n_one
    return records, dict(job=data["job"], node=data["node"], decisions=sum(len(e["actions"]) for e in episodes),
                         episodes=[dict(seed=e["seed"],decisions=len(e["actions"]),physical_terminal=e["physical_terminal"])
                                   for e in episodes], result_sha256=digest(root/"episodes.json"),
                         receipt_sha256=digest(root/"receipt.json")), witnesses


def aggregate(rows):
    n = len(rows)
    c = Counter(r["event"] for r in rows)
    metrics = np.array([c["hit"], c["hit"]+c["unknown"],
                        sum(r["restricted_time_lower"] for r in rows),
                        sum(r["restricted_time_upper"] for r in rows)],dtype=float)
    return n, metrics


def summarize(rows, draws, seed_ids):
    n, totals = aggregate(rows)
    counts = Counter(r["event"] for r in rows)
    values = totals/n
    ci = None
    if len(seed_ids)>1:
        clustered = [aggregate([r for r in rows if r["seed"]==s]) for s in seed_ids]
        ns = np.array([n for n,_ in clustered])[draws].sum(axis=1)
        included = ns>0
        simulations = np.stack([t for _,t in clustered])[draws].sum(axis=1)[included]/ns[included,None]
        ci = dict(arrival_bounds=[float(np.quantile(simulations[:,0],.025)),float(np.quantile(simulations[:,1],.975))],
                  time_bounds=[float(np.quantile(simulations[:,2],.025)),float(np.quantile(simulations[:,3],.975))],
                  valid_seed_draws=int(included.sum()),total_seed_draws=len(draws))
    return dict(noninitial_requests=n,hits=counts["hit"],known_misses=counts["miss"],unknown=counts["unknown"],
                arrival_rate_bounds=values[:2].tolist(),restricted_decision_mean_bounds=values[2:].tolist(),
                seed_bootstrap_envelope=ci)


def panels(records, witnesses=None):
    selected = dict(all=records, pilot_seed_disjoint=[r for r in records if r["seed"] != 51000],
                    same_pilot_seed=[r for r in records if r["seed"] == 51000],
                    two_pilot_histories=[r for r in records if (r["source"],r["repeat"]) in {(0,0),(8,0)}])
    result = {}
    for name, rows in selected.items():
        seeds = sorted({r["seed"] for r in rows})
        keys = {(r["source"],r["repeat"]) for r in rows}
        draws = np.random.default_rng(417).integers(len(seeds),size=(10000,len(seeds)))
        base = dict(seeds=seeds,histories=len(keys),initially_satisfied=len(keys),
                    declared_directed_comparisons=len(rows)*14,structural_matched_FIRST=0,
                    **summarize(rows,draws,seeds),
                    per_goal={g:summarize([r for r in rows if r["goal"]==g],draws,seeds) for g in range(16)})
        if witnesses is not None:
            witnessed = sum(witnesses[k] for k in keys)
            base["third_command_observed_orders_among_unordered_pairs"] = dict(
                both=0,one=witnessed,neither=len(keys)*105-witnessed)
        result[name] = base
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native_start_release",type=Path)
    parser.add_argument("--result",type=Path)
    parser.add_argument("--out",type=Path,default=HERE)
    args = parser.parse_args()
    bank, scans = load_starts(args.native_start_release)
    partial = first_discovery(bank,scans)
    records, native, witnesses = partial, None, None
    if args.result is not None:
        records, native, witnesses = score_native(args.result,bank,scans)
        def key(r):
            return r["source"],r["repeat"],r["goal"]
        raw = {key(r):r for r in records}
        for r in partial:
            full = raw[key(r)]
            if ((r["event"]!="unknown" and (r["event"],r["first_time"])!=(full["event"],full["first_time"]))
                    or r["restricted_time_lower"]>full["restricted_time_lower"]):
                raise ValueError("Native result contradicts sealed discovery information")
    if (len(records)!=720 or len({(r["source"],r["repeat"],r["goal"]) for r in records})!=720):
        raise ValueError("Lost a declared noninitial request")
    name = "native" if native else "partial"
    args.out.mkdir(parents=True,exist_ok=True)
    result = dict(schema="intrmotiv/sealed-uniform-score/v1",scope=name,starts_sha256=STARTS_SHA,native=native,
                  seed_bootstrap=dict(unit="entire discovery seed",draws=10000,seed=417,level=.95),
                  panels=panels(records,witnesses))
    (args.out/f"{name}.json").write_text(json.dumps(result,indent=2)+"\n")
    with (args.out/f"{name}_requests.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,list(records[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print({k:(v["hits"],v["known_misses"],v["unknown"]) for k,v in result["panels"].items()})


if __name__ == "__main__":
    main()

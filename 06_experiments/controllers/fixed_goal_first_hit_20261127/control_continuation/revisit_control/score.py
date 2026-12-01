"""Paired development scores by start and target, with timeout and censor bounds."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

from hpc_runs.first_hit_control.aggregate_evaluation import first_before_interval

HERE=Path(__file__).resolve().parent
BLOCKS=(0,5,10,15)


def archived(blocks):
    root=HERE.parent
    def load(f):
        return json.loads(gzip.decompress((root/f).read_bytes()))
    old,patch=load("native/independent_resets/outcomes.json.gz"),load("dg4_arrival/revisit.json.gz")
    rows=[]
    for b in blocks:
        for record in old[str(b)]:
            if record["policy"]=="blind":
                rows.append(dict(record,policy="archived_blind"))
            elif record["command"]==4 and b%16!=4:
                fixed,=[x for x in patch[str(b)] if x["policy"]=="direct"]
                rows.append(dict(fixed,policy="corrected"))
            else:rows.append(dict(record,policy="corrected"))
    return rows


def metrics(rows, horizon=256):
    paths={p["command"]:p for p in rows}
    if set(paths)!=set(range(16)) or len(rows)!=16:raise ValueError("Incomplete panel")
    source,=set(p["source"] for p in rows)
    seed,=set(p["seed"] for p in rows)
    def score(p,g,r):
        def event(k):
            t=p["times"][k]
            return dict(issued=p["issued"],elapsed=p["elapsed"],hit_time=t,censored=p["censored"] and t is None)
        return np.array(first_before_interval(event(g),event(r),horizon))
    records=[]
    for g,p in sorted(paths.items()):
        if g==source:continue
        targets=[r for r in paths if r not in (source,g)]
        contrast=np.array([score(p,g,r)-score(paths[r],g,r)[::-1] for r in targets]).mean(axis=0)
        t=p["times"][g]
        if not p["issued"]:raise ValueError("Ungrounded panel")
        records.append(dict(goal=g,hit=t is not None,uncertain=p["censored"] and t is None,
                            time=t if t is not None else horizon,order=contrast.tolist(),seed=seed,
                            mapped=(p.get("mapped_entry") is not None) if "mapped_entry" in p else None,
                            unknown=p.get("unknown"),edges=p.get("edges"),distinct=p.get("distinct")))
    return records


def aggregate(rows):
    return dict(requests=len(rows),hits=sum(r["hit"] for r in rows),uncertain=sum(r["uncertain"] for r in rows),
                mean_time_with_misses=float(np.mean([r["time"] for r in rows])),
                order_bounds=np.mean([r["order"] for r in rows],axis=0).tolist(),
                mapped_entries=(sum(r["mapped"] for r in rows) if all(r["mapped"] is not None for r in rows) else None),
                paths_with_unsurveyed_bins=(sum(r["unknown"]>0 for r in rows) if all(r["unknown"] is not None for r in rows) else None),
                distinct_transition_edges=(len({tuple(edge) for r in rows for edge in r["edges"]}) if all(r["edges"] is not None for r in rows) else None))


def run(packets,blocks=BLOCKS):
    rows=archived(blocks)
    for f in packets:
        data=json.loads(gzip.decompress(f.read_bytes()) if f.suffix==".gz" else f.read_bytes())
        rows+=data["records"]
    ref={(r["block"],r["command"]):r for r in rows if r["policy"]=="corrected"}
    result={}
    for name in sorted({r["policy"] for r in rows}):
        scored={}
        for b in blocks:
            panel=[r for r in rows if (r["policy"],r["block"])==(name,b)]
            if len(panel)!=16:continue
            for r in panel:
                old=ref[b,r["command"]]
                if old["seed"]!=r["seed"] or old["source"]!=r["source"] or r["times"][r["source"]]!=0:
                    raise ValueError("Start differs from archived control")
                if name=="static" and any(old[k]!=r[k] for k in ("elapsed","times","censored","issued")):
                    raise ValueError("Replayed control differs from independent archive")
            scored[b]=metrics(panel)
        if not scored:continue
        values=sum(scored.values(),[])
        result[name]=dict(all=aggregate(values),by_start={b:aggregate(x) for b,x in scored.items()},
                          by_goal={g:aggregate([r for r in values if r["goal"]==g]) for g in range(16)
                                   if any(r["goal"]==g for r in values)})
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("packets",nargs="*",type=Path)
    p.add_argument("--reserved",action="store_true")
    args=p.parse_args()
    print(json.dumps(run(args.packets,range(16,32) if args.reserved else BLOCKS),indent=2,allow_nan=False))

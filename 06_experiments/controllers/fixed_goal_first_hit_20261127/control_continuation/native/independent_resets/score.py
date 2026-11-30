"""Compute matched ordering and blocked seed-bootstrap intervals from the independent native trials."""
import argparse
import json
from pathlib import Path

import numpy as np
from hpc_runs.first_hit_control.aggregate_evaluation import first_before_interval


def score(blocks):
    if set(blocks) != set(range(64)):
        raise ValueError("Expected every predeclared block, including explicit missing starts")
    outcomes = np.zeros((2,64,16,8))
    reachable = np.zeros((64,16),bool)
    seeds = set()
    for b, rows in sorted(blocks.items()):
        s = b % 16
        if len(rows)!=32 or any(r["source"]!=s or r["block"]!=b for r in rows):
            raise ValueError("Different independent block or incomplete command panel")
        present={r["seed"] for r in rows if r["issued"]}
        if len(present)>1 or present & seeds or any(not 71000+16*b<=k<71000+16*(b+1) for k in present):
            raise ValueError("Independent discovery seeds did not reproduce")
        seeds.update(present)
        for i,policy in enumerate(("planned","blind")):
            paths={r["command"]:r for r in rows if r["policy"]==policy}
            if set(paths)!=set(range(16)):raise ValueError("Missing command")
            def interval(cmd,g,c):
                path=paths[cmd]
                def event(k):
                    t=path["times"][k]
                    return dict(issued=path["issued"],hit_time=t,hit=t is not None,
                                censored=path["censored"] and t is None,elapsed=path["elapsed"])
                return first_before_interval(event(g),event(c),256)
            for g,p in paths.items():
                if g==s:continue
                own=p["times"][g]
                rivals=[c for c in range(16) if c not in (s,g)]
                reachable[b,g] |= any(paths[c]["times"][g] is not None for c in rivals)
                bounds=np.array([[*interval(g,g,c),*interval(c,g,c)] for c in rivals])
                lo,hi=(bounds[:,0]-bounds[:,3]).sum(),(bounds[:,1]-bounds[:,2]).sum()
                timed=bool(p["issued"] and (own is not None or not p["censored"]))
                time=own if own is not None else 256
                outcomes[i,b,g]=[1,p["issued"],own is not None,time if timed else 0,timed,lo,hi,len(rivals)]
    # Source-balanced design. A resampled block retains all of its commands and both policies.
    rng=np.random.default_rng(20261130)
    draws=rng.integers(4,size=(10000,16,4))*16+np.arange(16)[None,:,None]
    draws=draws.reshape(10000,64)
    def metrics(a):
        n,issued,hit,time,timed,lo,hi,pairs=a.sum(axis=0)
        sampled=a[draws].sum(axis=1)
        envelope=[np.quantile(sampled[:,5]/sampled[:,7],.025),np.quantile(sampled[:,6]/sampled[:,7],.975)]
        return dict(eligible=int(n),issued=int(issued),hits=int(hit),time_bounds=[time/n,(time+256*(n-timed))/n],
                    first_bounds=[lo/pairs,hi/pairs],bootstrap95=envelope,comparisons=int(pairs))
    results={p:dict(all=metrics(outcomes[i].sum(axis=1)),
                    targets={g:metrics(outcomes[i,:,g]) for g in range(16)})
             for i,p in enumerate(("planned","blind"))}
    return dict(independent_seeds=len(seeds),witness_under_alternate=int(reachable.sum()),policies=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    a=p.parse_args()
    print(json.dumps(score({b:json.loads((a.root/f"block_{b:02}/outcomes.json").read_text()) for b in range(64)}),
                     indent=2,allow_nan=False))

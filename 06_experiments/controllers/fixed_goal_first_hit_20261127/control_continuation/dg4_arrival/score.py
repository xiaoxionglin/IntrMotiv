"""Score matched deadline and order effects. Keep every assigned independent start in the bounds."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

GOAL = 4
SOURCES = tuple(s for s in range(16) if s != GOAL)
OPTIONS = ("planned","blind","single","strict","ties","direct","distilled")


def outcome(row,goal,rival=None):
    if not row["issued"]:
        return np.array([0.,1.])
    t=row["times"][goal]
    c=row["times"][rival] if rival is not None else None
    if t is not None or c is not None:
        val=float(t is not None and (c is None or t<c))
        return np.array([val,val])
    if row["censored"]:
        return np.array([0.,1.])
    if row["elapsed"]!=256:
        raise ValueError("No stopping event, timeout or censor")
    return np.zeros(2)


def subtract(x,y):
    return x-y[...,::-1]


def time_cost(row):
    if row["issued"]:
        t=row["times"][GOAL]
        if t is not None:return np.array([t,t])
        if row["censored"]:return np.array([row["elapsed"],256])
        if row["elapsed"]==256:return np.array([256,256])
        raise ValueError("Early unexplained stop")
    return np.array([0,256])


def summarize(blocks):
    if set(blocks)!=set(range(120)):
        raise ValueError("Expected 120 blocks")
    rng=np.random.default_rng(20261201)
    draws=(rng.integers(8,size=(10000,15,8))*15+np.arange(15)[None,:,None]).reshape(10000,120)
    weights=np.zeros((len(draws),120))
    np.add.at(weights,(np.arange(len(draws))[:,None],draws),1/120)
    def interval(x):
        mean=x.mean(axis=0)
        boot=weights @ x
        return dict(bounds=mean.tolist(),ci95=[float(np.quantile(boot[:,0],.025)),float(np.quantile(boot[:,1],.975))])
    data={p:{k:[] for k in ("arrival","time","order","order_vs_blind")} for p in OPTIONS}
    spill={p:{g:[] for g in SOURCES} for p in OPTIONS if p!="blind"}
    original_orders={g:[] for g in SOURCES}
    other_arrivals={g:[] for g in SOURCES}
    observed_seeds=set()
    reach={"alternate_command":0,"only_DG4_command":0,"unwitnessed":0}
    for b in range(120):
        source=SOURCES[b%15]
        rows=blocks[b]
        if len(rows)!=22 or any(r["source"]!=source or r["block"]!=b for r in rows):
            raise ValueError("Unmatched starts")
        seeds={r["seed"] for r in rows}
        if len(seeds)!=1:raise ValueError("Mixed starts within block")
        seed=seeds.pop()
        if seed is not None:
            if seed in observed_seeds or not 88000+16*b<=seed<88016+16*b:
                raise ValueError("Invalid discovery seed")
            observed_seeds.add(seed)
        paths={(r["policy"],r["command"]):r for r in rows}
        rivals=[c for c in SOURCES if c!=source]
        alternate_witness=any(paths["planned",r]["issued"] and paths["planned",r]["times"][GOAL] is not None
                              for r in rivals)
        own_witness=any(paths[p,GOAL]["issued"] and paths[p,GOAL]["times"][GOAL] is not None for p in OPTIONS)
        category="alternate_command" if alternate_witness else "only_DG4_command" if own_witness else "unwitnessed"
        reach[category]+=1
        for g in SOURCES:
            if g==source:
                original_orders[g].append(np.zeros(2))
                other_arrivals[g].append(np.zeros(2))
                continue
            pairs=[subtract(outcome(paths["planned",g],g,c),outcome(paths["planned",c],g,c))
                   for c in set(range(16))-{source,g}]
            original_orders[g].append(np.mean(pairs,axis=0))
            other_arrivals[g].append(outcome(paths["planned",g],g))
        rival_order=np.mean([outcome(paths["planned",r],GOAL,r) for r in rivals],axis=0)
        def first_order(row):
            return np.mean([outcome(row,GOAL,r) for r in rivals],axis=0)
        neutral=first_order(paths["blind",GOAL])
        for p in OPTIONS:
            own=paths[p,GOAL]
            order=first_order(own)
            for k,val in (("arrival",outcome(own,GOAL)),("time", time_cost(own)),
                          ("order",np.zeros(2) if p=="blind" else subtract(order,rival_order)),
                          ("order_vs_blind",np.zeros(2) if p=="blind" else subtract(order,neutral))):
                data[p][k].append(val)
            if p!="blind":
                for g in SOURCES:
                    # Only the DG4-command trajectory can change for these targets.
                    # Retain assigned sources as strata; exclude initially present targets when averaging.
                    val=np.zeros(2) if g==source else subtract(outcome(paths["planned",4],g,4),outcome(own,g,4))/14
                    spill[p][g].append(val)
    result={}
    for p in OPTIONS:
        series={k:np.asarray(v) for k,v in data[p].items()}
        row={k:interval(v) for k,v in series.items()}
        for ref in ("planned","blind"):
            if ref==p:continue
            base=np.asarray(data[ref]["arrival"])
            diff=subtract(series["arrival"],base)
            plus=int((diff[:,0]==1).sum())
            minus=int((diff[:,1]==-1).sum())
            row["arrival_vs_"+ref]=dict(**interval(diff),gain_only=plus,loss_only=minus,
                unknown=int(np.sum(diff[:,0]!=diff[:,1])),
                exact_one_sided_p=(binomtest(plus,plus+minus,.5,alternative="greater").pvalue
                    if plus+minus and np.all(diff[:,0]==diff[:,1]) else None))
        if p!="blind":
            row["other_goal_order_delta"]={g:interval(np.asarray(v)*15/14) for g,v in spill[p].items()}
            row["other_goal_order"]={g:interval((np.asarray(v)+original_orders[g])*15/14) for g,v in spill[p].items()}
        result[p]=row
    # For each option the scientific claim requires both paired improvements.
    # Holm adjusts the resulting conjunction tests across all inspected replacement policies.
    options=[p for p in OPTIONS if p not in ("planned","blind")]
    if all(result[p]["arrival_vs_"+ref]["unknown"]==0 for p in options for ref in ("planned","blind")):
        conjunct={p:max(result[p]["arrival_vs_"+ref]["exact_one_sided_p"] if
                        result[p]["arrival_vs_"+ref]["exact_one_sided_p"] is not None else 1.
                        for ref in ("planned","blind")) for p in options}
        previous=0.
        for i,p in enumerate(sorted(options,key=conjunct.get)):
            previous=max(previous,min(1.,conjunct[p]*(len(options)-i)))
            result[p]["joint_improvement_holm_p"]=previous
    factorial={}
    for metric in ("arrival","order","time"):
        arrays={p:np.asarray(data[p][metric]) for p in ("direct","planned","strict","ties")}
        delta=subtract(arrays["direct"]+arrays["planned"],arrays["strict"]+arrays["ties"])
        factorial[metric]=interval(delta)
    return dict(blocks=len(blocks),issued_starts=len(observed_seeds),eligible=120,policies=result,reachability=reach,
                direct_by_tie_interaction=factorial,
                unchanged_other_arrivals={g:np.sum(v,axis=0).tolist() for g,v in other_arrivals.items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    with gzip.open(parser.parse_args().archive,"rt") as stream:
        print(json.dumps(summarize({int(k):v for k,v in json.load(stream).items()}),indent=2,allow_nan=False))

"""Reconcile deadline hits and every target–rival order comparison on the original 60 starts."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def first(row, target, rival):
    t,c=row["times"][target],row["times"][rival]
    if t is None and c is None and (not row["issued"] or row["censored"] or row["elapsed"] != 256):
        raise ValueError("Unidentified target–rival order")
    return int(t is not None and (c is None or t<c))


def diagnose():
    with gzip.open(HERE.parent/"native/independent_resets/outcomes.json.gz","rt") as f:
        blocks=json.load(f)
    strata=defaultdict(Counter)
    timing={p:[] for p in ("planned","blind")}
    before=Counter()
    paired=[]
    for b,rows in blocks.items():
        s=int(b)%16
        if s==4:continue
        paths={(r["policy"],r["command"]):r for r in rows}
        own, blind=(paths[p,4] for p in timing)
        hit=[r["times"][4] is not None for r in (own,blind)]
        paired.append([r["times"][4] for r in (own,blind)])
        group=("both" if all(hit) else "planner_only" if hit[0] else "blind_only" if hit[1] else "neither")
        strata[group]["starts"]+=1
        for p,r in zip(timing,(own,blind)):
            if r["times"][4] is not None:timing[p].append(r["times"][4])
        for rival in set(range(16))-{4,s}:
            a,n,x=first(own,4,rival),first(blind,4,rival),first(paths["planned",rival],4,rival)
            strata[group].update(planned=a,blind=n,rival_command=x)
            before.update(planned=a,blind=n,rival_command=x)
    n=len(paired)
    returns={p:sum(.99**(t-1) for t in v)/n for p,v in timing.items()}
    return dict(discounted_return=returns, strata=strata, score_numerators=before, order_denominator=840,
                hits_by_deadline={p:{d:sum(t<=d for t in a) for d in (8,16,32,64,128,256)} for p,a in timing.items()},
                median_hit_time={p:float(np.median(v)) for p,v in timing.items()})


if __name__=="__main__":
    print(json.dumps(diagnose(),indent=2))

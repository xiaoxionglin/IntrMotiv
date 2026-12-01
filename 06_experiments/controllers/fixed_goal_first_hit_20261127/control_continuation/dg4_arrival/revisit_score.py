"""Count repairs and regressions on the specific 60 matched starts that motivated the new study."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from diagnose import first

HERE=Path(__file__).resolve().parent


def summarize(archive):
    with gzip.open(archive,"rt") as f: changes=json.load(f)
    with gzip.open(HERE.parent/"native/independent_resets/outcomes.json.gz","rt") as f:original=json.load(f)
    if {int(k) for k in changes}!={b for b in range(64) if b%16!=4}:
        raise ValueError("Missing or repeated original starts")
    result={}
    for name in ("single","strict","ties","direct","distilled"):
        counts=Counter()
        for b,rows in changes.items():
            parent={(r["policy"],r["command"]):r for r in original[b]}
            own=next(r for r in rows if r["policy"]==name)
            ref,blind=parent["planned",4],parent["blind",4]
            if (not own["issued"] or own["seed"]!=ref["seed"] or own["block"]!=int(b)
                    or own["source"]!=int(b)%16 or own["command"]!=4 or own["censored"]):
                raise ValueError("Unmatched original query")
            hit,base,bhit=(r["times"][4] is not None for r in (own,ref,blind))
            counts.update(hits=hit,planner_hits_retained=hit and base,planner_hits_lost=base and not hit,
                          new_vs_planner=hit and not base,blind_only_recovered=hit and bhit and not base,
                          neither_recovered=hit and not bhit and not base,decisions=own["elapsed"])
            for c in set(range(16))-{4,own["source"]}:
                counts["net_first"]+=first(own,4,c)-first(parent["planned",c],4,c)
        result[name]=dict(**counts,order_pp=100*counts["net_first"]/840,mean_time=counts["decisions"]/60)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    print(json.dumps(summarize(p.parse_args().archive),indent=2))

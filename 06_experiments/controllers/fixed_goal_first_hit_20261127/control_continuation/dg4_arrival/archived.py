"""Recombine actually executed DG4 and rival commands from the previous native held-out panel."""
import gzip
import json
from pathlib import Path
import numpy as np
from diagnose import first

HERE=Path(__file__).resolve().parent


def results():
    full=HERE.parent/"native/full_results"
    with gzip.open(full/"fresh_tables.json.gz","rt") as f:
        summary=json.load(f)
    with gzip.open(full/"fresh_command_times.json.gz","rt") as f:
        archive=json.load(f)
    selected=summary["pilot_seed_disjoint"]["known_discovery_seeds"]
    starts={}
    for r in archive["rows"]:
        if r["seed"] in selected and r["source"]!=4:
            keys=(r["source"],r["seed"],r["repeat"])
            starts.setdefault(keys,{})[r["policy"],r["goal"]]=dict(
                times=r["first_winner_times"],issued=True,censored=r["censored"],elapsed=r["elapsed"])
    out={}
    for name in ("planned","one_step","distilled","blind"):
        vals=[]
        for (s,seed,_),paths in starts.items():
            own=paths[name,4]
            t=own["times"][4]
            rivals=set(range(16))-{s,4}
            alternative="blind" if name=="blind" else "planned"
            contrasts=[first(own,4,r)-first(paths[alternative,r],4,r) for r in rivals]
            vals.append([int(t is not None),t if t is not None else 256,sum(contrasts)])
        hits,steps,net=np.sum(vals,axis=0)
        out[name]=dict(hits=int(hits),starts=len(vals),mean_time=steps/len(vals),
                       hybrid_order=net/(len(vals)*14))
    return out


if __name__=="__main__":
    print(json.dumps(results(),indent=2))

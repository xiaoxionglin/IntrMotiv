"""Score matched command panels before recall starts and at the native deadline."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from revisit_control.score import metrics, run
sys.path.insert(0,str(HERE.parent/"revisit_control"))
from contrast import paired_interval


def early_metrics(rows):
    by_block={}
    for row in rows:
        stop=min(64,row["elapsed"])
        partial=dict(row, elapsed=stop, censored=row["censored"] and row["elapsed"]<=64,
                     times=[t if t is not None and t<=64 else None for t in row["times"]])
        by_block.setdefault(row["block"],[]).append(partial)
    if set(by_block)!=set(range(16,32)):
        raise ValueError("Incomplete start panel")
    values=[v for panel in by_block.values() for v in metrics(panel,64)]
    return dict(hits=sum(v["hit"] for v in values),requests=len(values),
                dg4_hits=sum(v["hit"] for v in values if v["goal"]==4),
                order_pp=100*np.mean([v["order"][0] for v in values]))


def summarize():
    packets=[HERE/"native.json.gz", HERE.parent/"directed_then_recall/native.json.gz"]
    scores=run(packets,range(16,32))
    all_rows=[]
    for p in packets:
        data=json.loads(gzip.decompress(p.read_bytes()))
        if len(data["records"])!=512:
            raise ValueError("Expected 16 starts and both complete policies")
        all_rows.extend(data["records"])
    keys=("competing_signed","competing_hit","directed_aware","directed_blind")
    return dict(early={k:early_metrics([r for r in all_rows if r["policy"]==k]) for k in keys},
                final={k:scores[k]["all"] for k in keys}, by_goal={k:scores[k]["by_goal"] for k in keys},
                contrasts={k:paired_interval(scores,"competing_signed",k) for k in keys[1:]})

if __name__=="__main__":
    print(json.dumps(summarize(),allow_nan=False,indent=2))

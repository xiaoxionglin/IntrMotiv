"""Summarize the observed return and the best order any late switch could attain."""
import gzip
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"revisit_control"))
from contrast import paired_interval
from score import metrics, run


def optimistic_prefix(rows, deadline):
    """Give each outstanding command its own goal at the first possible next step."""
    panel = []
    for row in rows:
        if row["censored"] or not row["issued"]:
            raise ValueError("This bound requires observed prefixes")
        if row["elapsed"]<=deadline:
            panel.append(row)
            continue
        times = [t if t is not None and t<=deadline else None for t in row["times"]]
        times[row["command"]] = deadline+1
        panel.append(dict(row,times=times,elapsed=deadline+1))
    return metrics(panel)


def summarize():
    baseline = HERE.parent/"directed_then_recall/native.json.gz"
    candidate = HERE/"native.json.gz"
    blocks = range(16,32)
    scores = run([baseline,candidate],blocks)
    old = json.loads(gzip.decompress(baseline.read_bytes()))["records"]
    new = json.loads(gzip.decompress(candidate.read_bytes()))["records"]
    aware = {(r["block"],r["command"]):r for r in old if r["policy"]=="directed_aware"}
    paired = []
    for r in new:
        if r["policy"]=="reentry_aware" and r["source"]!=r["command"]:
            g = r["command"]
            previous = aware[r["block"],g]
            paired.append((g,previous["times"][g] is not None,r["times"][g] is not None))
    upper = [r for b in blocks for r in optimistic_prefix(
        [row for (block,_),row in aware.items() if block==b],128)]
    def effect(records):
        return 100*float(np.mean([r["order"][0] for r in records]))
    return dict(policies={k:v["all"] for k,v in scores.items()},
                goals={k:v["by_goal"] for k,v in scores.items() if k.startswith("reentry")},
                vs_prior=paired_interval(scores,"reentry_aware","directed_aware"),
                vs_blind=paired_interval(scores,"reentry_aware","reentry_blind"),
                gains=sum(not a and b for _,a,b in paired), losses=sum(a and not b for _,a,b in paired),
                late_order_ceiling_pp=effect(upper),
                ceiling_by_goal={g:effect([r for r in upper if r["goal"]==g]) for g in range(16)})

if __name__=="__main__":
    print(json.dumps(summarize(),indent=2,allow_nan=False))

"""Summarize route coverage at the same prefix length and known/unknown DG4 field entries."""
from collections import defaultdict
import argparse
import gzip
import json
from pathlib import Path
import numpy as np


def summarize(archive):
    with gzip.open(archive,"rt") as f:raw=json.load(f)
    trials={(r["block"],r["policy"]):r for r in raw["trials"] if r["issued"]}
    grouped=defaultdict(list)
    for (b,p),r in trials.items():
        comp=trials[b,r["compared_with"]]
        group=("both_hit" if r["hit_time"] is not None and comp["hit_time"] is not None else
               "own_only" if r["hit_time"] is not None else "comparison_only" if comp["hit_time"] is not None else "neither")
        for key in ("all",group):
            grouped[p,key].append(r)
    result=defaultdict(dict)
    for (p,g),rows in grouped.items():
        prefix=sum(x["route"]["common"] for x in rows)
        result[p][g]=dict(starts=len(rows),winner_hits=sum(r["hit_time"] is not None for r in rows),
               mapped_entries=sum(r["entry_time"] is not None for r in rows),
               initially_inside=sum(r["entry_time"]==0 for r in rows),
               no_mapped_entry_with_unknown=sum(r["entry_time"] is None and r["unknown_samples"]>0 for r in rows),
               winner_without_mapped_entry=sum(r["hit_time"] is not None and r["entry_time"] is None for r in rows),
               changed_action_on_common_prefix=sum(r["route"]["first_action_divergence"] is not None for r in rows),
               action_fractions={k:(np.sum([r["route"][k]["action_counts"] for r in rows],axis=0)/prefix).tolist()
                                 for k in ("own","comparison")},
               mean_distinct_winners=[float(np.mean([r["route"][k]["distinct_positive_winners"] for r in rows]))
                                      for k in ("own","comparison")],
               xy_units_per_decision=[sum(r["route"][k]["xy_length"] for r in rows)/prefix for k in ("own","comparison")],
               fraction_stationary=[sum(r["route"][k]["stationary_xy_steps"] for r in rows)/prefix for k in ("own","comparison")])
    return dict(atlas_sha256=raw["atlas_sha256"],policies=result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    print(json.dumps(summarize(p.parse_args().archive),indent=2,allow_nan=False))

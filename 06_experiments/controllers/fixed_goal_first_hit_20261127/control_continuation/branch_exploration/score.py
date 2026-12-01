"""Summarize every noninitial request while retaining the two parent reset groups."""
import gzip
import json
from pathlib import Path
import sys
from itertools import product

from design import BLOCKS, MOVES, POLICIES

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from revisit_control.score import aggregate, metrics


def summarize(path, policies=POLICIES):
    packet = json.loads(gzip.decompress(path.read_bytes()))
    records = packet["records"]
    expected = set(product(BLOCKS, range(MOVES), policies, range(16)))
    keys = [(r["block"],r["action"],r["policy"],r["command"]) for r in records]
    if set(keys) != expected or len(keys) != len(expected):
        raise ValueError("Missing or repeated native commands")
    result = {}
    for mode in policies:
        values, groups = [], {}
        for block, approach in product(BLOCKS, range(MOVES)):
            rows = {r["command"]: r for r in records if
                    (r["block"],r["action"],r["policy"]) == (block,approach,mode)}
            scored = metrics(list(rows.values()), horizon=255)
            for s in scored:
                raw = rows[s["goal"]]
                s.update(parent=block, matched=raw["approach_matched"], supported=raw["route_supported"],
                         replayed=raw["prefix_verified"])
            groups[f"{block}_{approach}"] = aggregate(scored)
            values.extend(scored)
        summary = aggregate(values)
        summary.update(initial=160-len(values), exact=sum(x["replayed"] for x in values),
                       unsupported=sum(not x["supported"] for x in values),
                       unsupported_arrivals=sum(x["hit"] and not x["supported"] for x in values),
                       matched=sum(x["matched"] for x in values))
        result[mode] = dict(all=summary, by_approach=groups,
                            by_parent={b: aggregate([x for x in values if x["parent"]==b]) for b in BLOCKS},
                            by_goal={g: aggregate([x for x in values if x["goal"]==g]) for g in range(16)})
    return result


if __name__ == "__main__":
    result = summarize(HERE/"native.json.gz")
    result.update(summarize(HERE/"completed.json.gz",policies=("complete",)))
    print(json.dumps(result, indent=2, allow_nan=False))

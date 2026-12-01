"""Paired rescues and late command ordering on the frozen 16-start transfer panel."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "revisit_control"))
from score import archived
from hpc_runs.first_hit_control.aggregate_evaluation import first_before_interval


def observed(row, goal, deadline=256):
    t = row["times"][goal]
    return t is not None and t <= deadline


def first(row, target, rival):
    def event(g):
        return dict(issued=row["issued"], elapsed=row["elapsed"], hit_time=row["times"][g],
                    censored=row["censored"] and row["times"][g] is None)
    lo, hi = first_before_interval(event(target), event(rival), 256)
    if lo != hi:
        raise ValueError("This audit requires resolved winner ordering")
    return int(lo)


def run():
    blocks = range(16, 32)
    rows = json.loads(gzip.decompress((HERE / "native.json.gz").read_bytes()))["records"]
    rows += archived(blocks)
    index = {(r["policy"], r["block"], r["command"]): r for r in rows}
    if len(index) != len(rows):
        raise ValueError("Duplicate command paths")
    policies = ("directed_aware", "corrected")
    rescues = np.zeros((16, 2), int)
    late = np.zeros((len(blocks), len(policies), 3), int)
    for i, block in enumerate(blocks):
        goals = set(range(16)) - {block % 16}
        for g in goals:
            changed, original = [index[k, block, g] for k in policies]
            def prefix(row):
                return [t if t is not None and t <= 64 else None for t in row["times"]]
            if (changed["seed"] != original["seed"] or changed["source"] != original["source"]
                    or prefix(changed) != prefix(original) or min(64,changed["elapsed"]) != min(64,original["elapsed"])
                    or any(r["censored"] or not r["issued"] for r in (changed, original))):
                raise ValueError("Different initial condition, early events, or unresolved path")
            if observed(changed, g) != observed(original, g):
                rescues[g, 0 if observed(changed, g) else 1] += 1
            for h in goals - {g}:
                alternate = index[policies[0], block, h]
                if any(observed(p, goal, 64) for p in (changed, alternate) for goal in (g,h)):
                    continue
                for j, k in enumerate(policies):
                    own, rival = index[k, block, g], index[k, block, h]
                    late[i,j] += (first(own,g,h), first(rival,g,h), 1)
    rng = np.random.default_rng(20261201)
    draws = rng.integers(len(blocks),size=(20000,len(blocks)))
    result = {}
    for j,k in enumerate(policies):
        own, rival, total = late[:,j].sum(0)
        sample = late[draws,j].sum(axis=1)
        if np.any(sample[:,2]==0):
            raise ValueError("No jointly unresolved pairs in a resample")
        effect = 100*(sample[:,0]-sample[:,1])/sample[:,2]
        result[k] = dict(own=int(own), alternate=int(rival), pairs=int(total),
                         order_pp=100*(own-rival)/total, interval=np.quantile(effect,[.025,.975]).tolist())
    return dict(rescued_and_lost=rescues.sum(0).tolist(), by_goal=rescues.tolist(), late_order=result)


if __name__ == "__main__":
    print(json.dumps(run(),indent=2))

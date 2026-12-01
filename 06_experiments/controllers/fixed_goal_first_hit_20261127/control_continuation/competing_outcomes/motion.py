"""Measure movement over the common observed early window for each matched query."""
from pathlib import Path
import hashlib
import json
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def path_for(root, mode, block, goal, start, release):
    folder = root/mode/"results"/f"{block}_route_{goal}"
    seal = read(folder/"receipt.json")
    path = folder/"trajectory.json"
    if (seal["binding"] != [release,start,block,"route",goal] or
            digest(path) != seal["files"]["trajectory.json"]):
        raise ValueError(f"Native trace changed at {path}")
    row = read(path)
    if not row["exact_start_verified"] or row["physical_done"] or not row["issued"]:
        raise ValueError("Incomplete trajectory prefix")
    return row


def measured(path, length):
    actions = path["executed_actions"][:length]
    obs = path["trajectory"][:length+1]
    if len(obs)!=length+1 or len(actions)!=length:
        raise ValueError("Missing observed post-action samples")
    stayed = sum(x["position"][:2]==y["position"][:2] for x,y in zip(obs,obs[1:]))
    unmoved = sum((x["position"],x["rotation"])==(y["position"],y["rotation"]) for x,y in zip(obs,obs[1:]))
    repeated = sum(a==b for a,b in zip(actions,actions[1:]))
    identities={g for x in obs for g in x["winner"]}
    return dict(stationary_xy=stayed,unchanged_pose=unmoved,repeated_action=repeated,identities=len(identities))


def run(base):
    old = base/"directed_recall_20261201_r1"
    new = base/"competing_outcomes_20261201_r1"
    roots = dict(hit=(new,"hit"),signed=(new,"signed"),original=(old,"aware"))
    signatures = {k:digest(root/"release.sha256") for k,(root,_) in roots.items()}
    rows = []
    for block in range(16,32):
        start = digest(base/f"independent_planner_64_20261130_r1/block_{block:02}/starts/receipt.json")
        for goal in set(range(16))-{block%16}:
            paths = {k:path_for(root,mode,block,goal,start,signatures[k]) for k,(root,mode) in roots.items()}
            length = min(64,*(r["elapsed"] for r in paths.values()))
            initial = [p["trajectory"][0] for p in paths.values()]
            if any(any(x[k]!=initial[0][k] for k in ("position","rotation","dg")) for x in initial):
                raise ValueError("Unmatched starts")
            rows.append(dict(block=block,goal=goal,length=length,measures={k:measured(p,length) for k,p in paths.items()}))
    return dict(releases=signatures,rows=rows)

if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,separators=(",",":")))

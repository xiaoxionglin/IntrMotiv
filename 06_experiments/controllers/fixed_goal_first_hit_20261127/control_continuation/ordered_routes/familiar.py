"""Score two prospective rules on reward-free tapes from recognizable starts."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(base):
    calibration = base / "anchor_routes_20261201_r1"
    old = base / "independent_planner_64_20261130_r1"
    signature = digest(calibration / "release.sha256")
    records, hashes = [], []
    for block in range(48,64):
        packet = calibration / "anchors" / str(block)
        start = digest(old / f"block_{block:02}/starts/receipt.json")
        seal = json.loads((packet / "receipt.json").read_bytes())
        files = {f:digest(packet/f) for f in ("tapes.npz","coverage.json")}
        if seal != dict(binding=[signature,start,block],files=files):
            raise ValueError("Calibration changed")
        hashes.append(files["tapes.npz"])
        with np.load(packet / "tapes.npz") as bank:
            source = int(bank["source"])
            for goal in set(range(16)) - {source}:
                routes = []
                for i, size in enumerate(bank["lengths"]):
                    if not size:
                        continue
                    w = bank[f"w{i}"]
                    hits = np.flatnonzero(w==goal)
                    if len(hits):
                        t = int(hits[0]) + 1
                        rivals = len(set(w[:t-1].tolist()) - {source,16})
                        routes.append((rivals,t,i))
                if not routes:
                    raise ValueError("Expected complete witnessed coverage")
                shortest = min(routes,key=lambda q:(q[1],q[2]))
                ordered = min(routes)
                records.append(dict(block=block,source=source,goal=goal,shortest=shortest,ordered=ordered))
    return dict(records=records, hash=signature, tapes=hashes)


if __name__=="__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])),separators=(",",":")))

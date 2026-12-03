"""Locate persistent physical misses and same-reset reachability witnesses."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from endpoint_prospective import CONFIRMATION_SEEDS
from score_endpoint_memory import run as score_pair
from score_endpoint_memory_panel import MODES
from score_route_order import digest, read_packet


def approach(position, point):
    distances = np.linalg.norm(np.asarray(position) - point, axis=1)
    closest = int(distances.argmin())
    hits = np.flatnonzero(distances <= 200)
    return dict(initial=float(distances[0]), minimum=float(distances[closest]), closest_step=closest,
                entry=int(hits[0]) if len(hits) else None)


def run(root):
    panel = root / "endpoint_memory_panel.json"
    reference = json.loads(panel.read_text())
    points = [[np.asarray(t["position"]) for t in entry["targets"]]
              for entry in json.loads((root / "physical_panel.json").read_text())]
    totals = Counter()
    failures = []
    for seed in CONFIRMATION_SEEDS:
        grid = {}
        for goal in range(len(points)):
            packet = score_pair(root, goal, seed)
            for path in read_packet(root / "endpoint_memory" / f"{goal}_{seed}", packet["binding"]):
                grid[path["mode"], goal, path["choice"]] = path
        for goal, targets in enumerate(points):
            for choice, target in enumerate(targets):
                direct = [grid[mode, goal, choice] for mode in MODES]
                if direct[0]["physical"]["already_inside"]:
                    continue
                totals["eligible"] += 1
                if any(path["physical"]["times"][choice] is not None for path in direct):
                    continue
                own = [dict(mode=path["mode"], rival_entry=path["physical"]["times"][1-choice],
                            **approach(path["position"], target)) for path in direct]
                alternatives = []
                for (mode, dg, field), other in grid.items():
                    if (dg, field) == (goal, choice):
                        continue
                    check = approach(other["position"], target)
                    if check["entry"] is not None:
                        alternatives.append(dict(mode=mode, goal=dg, choice=field, time=check["entry"]))
                assert alternatives and all(r["entry"] is None for r in own)
                by_distance = min(p["minimum"] for p in own)
                rival = any(p["rival_entry"] is not None for p in own)
                rival_request = any(r["goal"] == goal for r in alternatives)
                totals.update(failures=1, within_250=int(by_distance <= 250), within_300=int(by_distance <= 300),
                              within_400=int(by_distance <= 400), entered_rival=int(rival),
                              same_dg_witness=int(rival_request))
                failures.append(dict(seed=seed, goal=goal, choice=choice, own=own,
                                     witnesses=alternatives))
    assert totals["eligible"] == reference["pooled"][MODES[0]]["eligible"]
    return dict(source=digest(panel), pooled=totals, failures=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

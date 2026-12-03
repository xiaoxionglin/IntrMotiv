"""Score full matched memory variants against alternate commands and blind dispatch."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from endpoint_prospective import CONFIRMATION_SEEDS
from score_blind_dispatch import dispatch
from score_endpoint_memory import run as score_pair
from score_route_order import read_packet


MODES = ("arrival_events_graph", "replay_memory_graph", "uniform_memory_graph")


def audit(root):
    panel = json.loads((root / "physical_panel.json").read_text())
    assert [entry["goal"] for entry in panel] == list(range(16))
    targets = [np.asarray([t["position"] for t in entry["targets"]]) for entry in panel]
    pooled = {mode: Counter() for mode in MODES}
    by_occurrence = {mode: {} for mode in MODES}
    by_seed = {}
    for seed in CONFIRMATION_SEEDS:
        traces = {mode: {} for mode in MODES}
        initial = None
        for goal in range(len(targets)):
            packet = score_pair(root, goal, seed)
            for path in read_packet(root / "endpoint_memory" / f"{goal}_{seed}", packet["binding"]):
                trace = np.asarray(path["position"])
                if initial is None:
                    initial = trace[0]
                assert np.array_equal(trace[0], initial)
                traces[path["mode"]][goal, path["choice"]] = trace
        by_seed[seed] = {}
        for mode, grid in traces.items():
            reset_counts = Counter()
            for row in dispatch(grid, targets, initial):
                goal, choice = row["goal"], row["choice"]
                switched = 2 * goal + (1 - choice)
                counts = dict(eligible=1, own_arrival=row["own_arrival"], own_first=row["own_first"],
                              switched_arrival=int(switched in row["reached"]),
                              switched_first=int(switched in row["first"]),
                              blind_arrival_numerator=row["blind_arrival"],
                              blind_first_numerator=row["blind_first"],
                              miss_with_witness=int(not row["own_arrival"] and bool(row["reached"])))
                reset_counts.update(counts)
                by_occurrence[mode].setdefault(f"{goal}:{choice}", Counter()).update(counts)
            by_seed[seed][mode] = reset_counts
            pooled[mode].update(reset_counts)
    assert all(pooled[mode]["eligible"] == 242 for mode in MODES)
    return dict(packets=len(CONFIRMATION_SEEDS) * len(targets), blind_draws_per_query=32,
                pooled=pooled, by_seed=by_seed, by_occurrence=by_occurrence)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive.resolve()), indent=2))

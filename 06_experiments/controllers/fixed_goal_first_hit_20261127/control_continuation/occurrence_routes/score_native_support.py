"""Audit recorded spatial transition support along authenticated native control paths."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from pose_support import pose_key
from score import tapes
from score_belief_control import run as score_control
from score_route_order import read_packet


def cells(position):
    return [key[:2] for key in pose_key(np.asarray(position), np.zeros(len(position)), 100)]


class SpatialSupport:
    def __init__(self, packets):
        self.origins = set()
        self.actions = set()
        self.hops = set()
        for tape in packets:
            nodes = cells(tape["position"])
            for source, action, successor in zip(nodes[:-1], tape["actions"], nodes[1:], strict=True):
                self.origins.add(source)
                self.actions.add((source, action))
                self.hops.add((source, action, successor))

    def classify(self, source, action, successor):
        if source not in self.origins:
            return "unknown_cell"
        if (source, action) not in self.actions:
            return "unobserved_action"
        if (source, action, successor) not in self.hops:
            return "unobserved_successor"
        return "observed_at_some_heading"


def path_support(path, index):
    nodes = cells(path["position"])
    transitions = [
        ("fallback" if fallback else "graph", index.classify(source, action, successor))
        for source, action, successor, fallback in
        zip(nodes[:-1], path["actions"][:len(nodes) - 1], nodes[1:],
            path["pose_fallback"][:len(nodes) - 1], strict=True)
    ]
    first = path["physical"]["first"]
    before_first = path["physical"]["times"][first] if first is not None else len(transitions)
    return {window: Counter(f"{decision}/{support}" for decision, support in transitions[:limit])
            for window, limit in (("first16", 16), ("before_region", before_first))}


def run(root):
    root = root.resolve()
    index = SpatialSupport(tape for block, tape in tapes(root) if block < 44)
    rows = []
    for seed in range(847000, 847004):
        for goal in range(16):
            certified = score_control(root, goal, seed)
            assert certified["oracle_parity"]
            paths = read_packet(root / "pose_belief" / f"{goal}_{seed}", certified["binding"])
            for path, matched in zip(paths, certified["rows"], strict=True):
                if matched["outcome"] == "already_inside":
                    continue
                assert path["mode"] == matched["mode"] and path["choice"] == matched["choice"]
                rows.append(dict(seed=seed, goal=goal, **matched, support=path_support(path, index)))
    assert len(rows) == 124 * 3
    pooled, by_seed, by_outcome = {}, {}, {}
    for row in rows:
        mode = row["mode"]
        keys = (pooled.setdefault(mode, {}), by_seed.setdefault(row["seed"], {}).setdefault(mode, {}),
                by_outcome.setdefault(mode, {}).setdefault(row["outcome"], {}))
        for d in keys:
            d["paths"] = d.get("paths", 0) + 1
            for window, counts in row["support"].items():
                d.setdefault(window, Counter()).update(counts)
    return dict(packets=64, eligible_paths=len(rows), pooled=pooled, by_seed=by_seed, by_outcome=by_outcome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive), indent=2))

"""Test whether task-free edge value predicts additional first-region paths."""
import argparse
import json
from pathlib import Path

import numpy as np

from bridge_value import BridgeValue
from pose_support import pose_key, predecessors, reachable, zone
from score import tapes


def collect(root):
    base, candidates, queries = [], [], []
    for block, tape in tapes(root):
        keys = pose_key(tape["position"], tape["rotation"][:, 1], 100)
        edges = list(zip(keys, keys[1:]))
        if block < 44:
            base.extend(edges)
        else:
            candidates.extend(edges)
            queries.extend(keys[:-1:16])
    known = set(base)
    origins = {u for u, _ in known}
    # Hold the starting pose fixed in the explored graph. Count a previously
    # unseen successor as an isolated state before inserting a proposed edge.
    novel = sorted(set((u, v) for u, v in candidates if u in origins and u != v) - known)
    return known, novel, queries


def utility(graph, candidates, queries, panel):
    nodes = list(graph)
    positions = np.asarray(nodes)[:, :2] * 100
    values = np.zeros(len(candidates), dtype=int)
    for targets in panel:
        for choice in (0, 1):
            flags = zone(positions, targets, 100, choice)
            success = {n for n, z in zip(nodes, flags) if z == choice}
            blocked = {n for n, z in zip(nodes, flags) if z == 1 - choice}
            original = reachable(graph, success, blocked)
            available_queries = [q for q in queries if q in graph and q not in success and q not in blocked]
            for i, (origin, successor) in enumerate(candidates):
                if origin in blocked or successor not in original or original[successor] >= 128:
                    continue
                # A useful single edge must occur before an old suffix. The
                # backward search may traverse that proposed edge at most once.
                budget = 127 - original[successor]
                prefixes = reachable(graph, {origin}, blocked, horizon=budget)
                values[i] += sum(q in prefixes and q not in original for q in available_queries)
    return values


def run(root):
    known, novel, origins = collect(root)
    graph = predecessors(*zip(*sorted(known)))
    for u, v in novel:
        graph[u]
        graph[v]
    model = BridgeValue(list(graph), sorted(known))
    gain = np.array([model.gain(u, v) for u, v in novel])
    selected = np.argsort(-gain, kind="stable")[:64]
    remainder = np.setdiff1d(np.arange(len(novel)), selected)
    uniform = np.random.default_rng(20261203).choice(remainder, size=len(selected), replace=False)
    subset = np.concatenate((selected, uniform))
    panel = [[t["position"] for t in entry["targets"]]
             for entry in json.loads((root / "physical_panel.json").read_text()) if len(entry["targets"]) == 2]
    value = utility(graph, [novel[i] for i in subset], origins, panel)
    return dict(candidates=len(novel), nonzero_bridge_gain=int(np.count_nonzero(gain)),
                unique_base_edges=len(known), probes=len(origins), outcomes=[
                    dict(arm=arm, edges=len(ids), total_structural_gain=int(gain[ids].sum()),
                         useful_edges=int(np.count_nonzero(values)),
                         summed_new_first_region_paths=int(values.sum()))
                    for arm, ids, values in (("bridge", selected, value[:len(selected)]),
                                             ("uniform_remaining", uniform, value[len(selected):]))
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.bank), indent=2))

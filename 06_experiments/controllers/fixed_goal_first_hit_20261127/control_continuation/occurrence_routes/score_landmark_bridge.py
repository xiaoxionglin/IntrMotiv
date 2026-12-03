"""Test whether bounded, goal-free landmarks predict useful physical bridges."""
import argparse
import json
from pathlib import Path

import numpy as np

from bridge_value import BridgeValue
from landmark_bridge import LandmarkBridge, spread
from pose_support import pose_key, predecessors
from score import entry_indices, tapes
from score_bridge_value import collect, utility


def registrations(root):
    starts = []
    anchors = [[] for _ in range(16)]
    for block, tape in tapes(root):
        if block >= 44:
            continue
        keys = pose_key(tape["position"], tape["rotation"][:, 1], 100)
        starts.append(keys[0])
        for i in entry_indices(tape["winner"]):
            anchors[tape["winner"][i]].append(keys[i])
    return list(dict.fromkeys(starts)), list(dict.fromkeys(node for a in anchors for node in spread(a)))


def run(root, discount=None):
    known, novel, origins = collect(root)
    graph = predecessors(*zip(*sorted(known)))
    for u, v in novel:
        graph[u]
        graph[v]
    starts, anchors = registrations(root)
    structural = BridgeValue(list(graph), sorted(known))
    landmarks = LandmarkBridge(list(graph), sorted(known), starts, anchors, discount=discount)
    gains = {name: np.array([objective.gain(u, v) for u, v in novel])
             for name, objective in (("global", structural), ("landmarks", landmarks))}
    subsets = {name: np.argsort(-value, kind="stable")[:64] for name, value in gains.items()}
    subsets["uniform"] = np.random.default_rng(20261203).choice(len(novel), size=64, replace=False)
    subset = np.unique(np.concatenate(list(subsets.values())))
    panel = [[t["position"] for t in entry["targets"]]
             for entry in json.loads((root / "physical_panel.json").read_text()) if len(entry["targets"]) == 2]
    values = dict(zip(subset, utility(graph, [novel[i] for i in subset], origins, panel)))
    return dict(candidates=len(novel), starts=len(starts), anchors=len(anchors), discount=discount,
                initially_unreachable=int(landmarks.unsolved.sum()),
                candidates_with_landmark_gain=int(np.count_nonzero(gains["landmarks"])), results=[
                    dict(arm=name, edges=len(ids), structural_gain=int(gains["global"][ids].sum()),
                         landmark_gain=float(gains["landmarks"][ids].sum()),
                         useful_edges=int(sum(values[i] > 0 for i in ids)),
                         physical_path_gain=int(sum(values[i] for i in ids)))
                    for name, ids in subsets.items()
                ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("--discount", type=float)
    args = parser.parse_args()
    print(json.dumps(run(args.bank, args.discount), indent=2))

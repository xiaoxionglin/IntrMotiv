"""Measure fitted route support for three predeclared target radii."""
import argparse
import json
from pathlib import Path

import numpy as np

from arrival_events import ArrivalEvents, labels
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes


def audit(root, panel):
    data = list(tapes(root))
    training = [tape for block, tape in data if block < 44]
    base = PoseModel(training)
    graph = ArrivalEvents(base, training)
    queries = []
    for block, tape in data:
        if block >= 44:
            keys = pose_key(tape["position"][:-1], tape["rotation"][:-1, 1], base.width)
            queries.append((block, tape["position"][:-1], np.array([base.index.get(k, -1) for k in keys])))
    reports = []
    for entry in panel:
        centers = [p["position"] for p in entry["targets"]]
        for choice in (0, 1):
            values = {radius: graph.solve(centers, choice, arrival_slack=True, target_radius=radius)[1][-1]
                      for radius in (200, 100, 50)}
            for block, xy, nodes in queries:
                outside_both = labels(xy, centers) < 0
                known = nodes[outside_both & (nodes >= 0)]
                supported = {radius: int(np.count_nonzero(v[known] > 0)) for radius, v in values.items()}
                reports.append(dict(block=block, goal=entry["goal"], choice=choice,
                                    known=len(known), supported=supported))
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    panel = json.loads((args.archive / "physical_panel.json").read_text())
    print(json.dumps(audit(args.archive, panel), indent=2))

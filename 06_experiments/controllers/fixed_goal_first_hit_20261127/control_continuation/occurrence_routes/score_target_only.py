"""Audit graph support with and without a competing region as a terminal state."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_control import PoseModel
from pose_support import pose_key
from score import tapes


def run(root, panel):
    data = list(tapes(root))
    model = PoseModel([tape for block, tape in data if block < 44])
    solutions = []
    for entry in panel:
        targets = np.asarray([target["position"] for target in entry["targets"]])
        for choice in (0, 1):
            ordered, v_ordered = model.solve(targets, choice)
            direct, v_direct = model.solve(targets, choice, avoid_rival=False)
            assert (v_direct >= v_ordered - 1e-12).all()
            solutions.append((entry["goal"], choice, targets,
                              ordered[-1], direct[-1], v_ordered[-1], v_direct[-1]))

    rows = []
    for block, tape in data:
        if block < 44:
            continue
        x = tape["position"][:-1, :2]
        nodes = np.asarray([model.index.get(key, -1) for key in
                            pose_key(x, tape["rotation"][:-1, 1], model.width)])
        for goal, choice, targets, ordered, direct, v_ordered, v_direct in solutions:
            distance = np.linalg.norm(x[:, None] - targets[None], axis=-1)
            outside = (distance > 200).all(axis=1)
            eligible = outside & (nodes >= 0)
            agreed = (ordered[nodes] >= 0) & (direct[nodes] >= 0)
            inside_rival = (distance[:, choice] > 200) & (distance[:, 1 - choice] <= 200)
            selected = nodes[eligible]
            rows.append(dict(block=block, goal=goal, choice=choice,
                             eligible=int(outside.sum()), known=int(eligible.sum()),
                             ordered_path=int((ordered[selected] >= 0).sum()),
                             direct_path=int((direct[selected] >= 0).sum()),
                             different_on_shared=int((eligible & agreed & (ordered[nodes] != direct[nodes])).sum()),
                             ordered_mass=float(v_ordered[selected].sum()), direct_mass=float(v_direct[selected].sum()),
                             starts_in_rival=int(inside_rival.sum()),
                             direct_path_from_rival=int((inside_rival & (nodes >= 0) & (direct[nodes] >= 0)).sum())))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    panel = json.loads((args.archive / "physical_panel.json").read_text())
    print(json.dumps(run(args.archive, panel), indent=2))

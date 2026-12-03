"""Select physically separated, repeatedly witnessed occurrences per learned DG."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from score import load


def select_pair(positions, blocks, radius=200, minimum_blocks=2):
    """Select two nonoverlapping physical neighborhoods from exploration alone."""
    if len(positions) < 2:
        return None
    # Collapse duplicate candidate centers but retain the observations of each
    # center when measuring support. Each center is an observed state.
    _, unique = np.unique(positions, axis=0, return_index=True)
    unique.sort()
    candidates = positions[unique]
    neighborhoods = cKDTree(positions).query_ball_point(candidates, radius)
    support = np.array([len(np.unique(blocks[neighbors])) for neighbors in neighborhoods])
    pair = None
    priority = None
    for a in range(len(candidates)):
        if support[a] < minimum_blocks:
            continue
        candidates_b = np.flatnonzero(
            (np.arange(len(candidates)) > a) & (support >= minimum_blocks)
            & (np.linalg.norm(candidates - candidates[a], axis=1) > 2 * radius)
        )
        for b in candidates_b:
            rank = (min(support[a], support[b]), support[a] + support[b], -a, -int(b))
            if priority is None or rank > priority:
                pair, priority = (a, int(b)), rank
    if pair is None:
        return None
    return tuple((int(unique[i]), int(support[i])) for i in pair)


def panel(data):
    entries = []
    for goal in range(16):
        rows = np.flatnonzero(data["winner"] == goal)
        pair = select_pair(data["pose"][rows], data["block"][rows])
        targets = []
        for i, support in pair or ():
            row = rows[i]
            targets.append(dict(position=data["pose"][row].tolist(),
                                sensor=data["sensor"][row].tolist(), logits=data["logits"][row].tolist(),
                                reference_block=int(data["block"][row]), support_blocks=support))
        entries.append(dict(goal=goal, targets=targets))
    return entries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(panel(load(args.bank)), indent=2))

"""Audit whether the sensory route label picks the requested physical occurrence."""
import argparse
import json
from pathlib import Path

import numpy as np

from bank import Transform
from score import tapes

RETENTION = (1.0, 0.5, 0.25, 0.1)


def candidate_masks(distance, identity, choice, retained=RETENTION):
    """Keep the closest fraction of assigned same-DG successors by sensory distance."""
    assigned = np.flatnonzero(identity & (distance[:, choice] < distance[:, 1 - choice]))
    order = assigned[np.argsort(distance[assigned, choice], kind="stable")]
    for fraction in retained:
        count = int(np.ceil(fraction * len(order)))
        mask = np.zeros(len(identity), dtype=bool)
        mask[order[:count]] = True
        yield fraction, mask


def future_support(match, terminal, horizon=128):
    """Count recorded origins with a matching successor before the tape ends."""
    reachable = np.zeros(len(match), dtype=bool)
    distance = horizon + 1
    for i in range(len(match) - 1, -1, -1):
        if terminal[i]:
            distance = horizon + 1
        distance = 1 if match[i] else distance + 1
        reachable[i] = distance <= horizon
    return reachable


def collect(root):
    data = {"sensor": [], "logits": [], "position": [], "winner": [], "block": [], "terminal": []}
    for block, tape in tapes(root):
        n = len(tape["actions"])
        for name in ("sensor", "logits", "position", "winner"):
            data[name].append(tape[name][1:])
        data["block"].append(np.full(n, block))
        data["terminal"].append(np.arange(n) == n - 1)
    return {name: np.concatenate(rows) for name, rows in data.items()}


def audit(data, panel):
    kwargs = dict(balance=True)
    sensor, logits = (Transform.fit(data[name], **kwargs) for name in ("sensor", "logits"))
    features = np.column_stack((sensor.apply(data["sensor"]), logits.apply(data["logits"])))
    def sensory_distances(targets):
        exemplars = np.stack([np.concatenate((sensor.apply(t["sensor"]), logits.apply(t["logits"])))
                              for t in targets])
        return np.linalg.norm(features[:, None] - exemplars[None], axis=-1)

    return score_labels(data, panel, sensory_distances)


def score_labels(data, panel, sensory_distances):
    results = []
    for entry in panel:
        goal, targets = entry["goal"], entry["targets"]
        if len(targets) != 2:
            continue
        distance = sensory_distances(targets)
        centers = np.array([t["position"] for t in targets])
        pose_distance = np.linalg.norm(data["position"][:, None, :2] - centers[None], axis=-1)
        identity = data["winner"] == goal
        # The exact exemplars and all tapes from their reset blocks are excluded
        # here. Thresholds still use only sensory distances over the whole bank.
        unexposed = ~np.isin(data["block"], [t["reference_block"] for t in targets])
        for choice in (0, 1):
            physical = identity & (pose_distance[:, choice] <= 200)
            rival = identity & (pose_distance[:, 1 - choice] <= 200)
            outcomes = []
            for fraction, mask in candidate_masks(distance, identity, choice):
                matched = mask & unexposed
                supported = future_support(mask, data["terminal"])
                outcomes.append(dict(retention=fraction, predicted=int(matched.sum()),
                                     correct=int((matched & physical).sum()),
                                     rival=int((matched & rival).sum()),
                                     neither=int((matched & ~physical & ~rival).sum()),
                                     supported_bank_origins=int(supported.sum())))
            results.append(dict(goal=goal, choice=choice, actual=int((physical & unexposed).sum()),
                                oracle_bank_origins=int(future_support(physical, data["terminal"]).sum()),
                                thresholds=outcomes))
    return dict(transitions=len(data["winner"]), targets=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    panel = json.loads((args.bank / "physical_panel.json").read_text())
    print(json.dumps(audit(collect(args.bank), panel), indent=2))

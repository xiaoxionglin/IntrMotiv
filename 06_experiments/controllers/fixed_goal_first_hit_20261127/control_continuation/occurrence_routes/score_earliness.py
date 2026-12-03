"""Audit equal-probability action ties on held-out reward-free poses."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pose_control import PoseModel
from pose_support import pose_key
from score import tapes


def audit(archive, panel):
    data = list(tapes(archive))
    model = PoseModel([tape for block, tape in data if block < 44])
    probe = [tape for block, tape in data if block >= 44]
    points = np.concatenate([tape["position"][:-1, :2] for tape in probe])
    yaw = np.concatenate([tape["rotation"][:-1, 1] for tape in probe])
    nodes = np.asarray([model.index.get(key, -1) for key in pose_key(points, yaw, model.width)])
    known = nodes >= 0
    result = []
    for command in panel:
        targets = np.asarray([target["position"] for target in command["targets"]])
        outside = (np.linalg.norm(points[:, None] - targets[None], axis=-1) > 200).all(axis=1)
        states = nodes[known & outside]
        for choice in (0, 1):
            policy, probability = model.solve(targets, choice)
            _, old = model.arrival_moments(policy, probability)
            earlier, new = model.arrival_moments(policy, probability, prefer_early=True)
            active = states[policy[-1, states] >= 0]
            weight = probability[-1, active]
            saved = old[-1, active] - new[-1, active]
            assert np.all(saved > -1e-10)
            result.append(dict(goal=command["goal"], choice=choice,
                               supported=len(active), changed_first_action=int(
                                   (policy[-1, active] != earlier[-1, active]).sum()),
                               improved_time=int((saved > 1e-10).sum()),
                               sum_conditional_decisions_saved=float((saved / weight).sum())))
    return result


def missed_occurrences(prior):
    """Compare the other controllers on each request the filtered arm never reached first."""
    grouped = {}
    for packet in prior["rows"]:
        assert packet["oracle_parity"]
        for row in packet["rows"]:
            key = (packet["goal"], row["choice"])
            grouped.setdefault(key, {}).setdefault(row["mode"], []).append(row)
    missed = []
    for (goal, choice), arms in sorted(grouped.items()):
        if any(row["outcome"] == "intended_first" for row in arms["belief_graph"]):
            continue
        missed.append(dict(goal=goal, choice=choice, arms={
            name: dict(eligible=sum(row["outcome"] != "already_inside" for row in rows),
                       intended_first=sum(row["outcome"] == "intended_first" for row in rows),
                       eventual_target=sum(row["target_arrived"] and row["outcome"] != "already_inside"
                                           for row in rows))
            for name, rows in arms.items()
        }))
    return missed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("native_summary", type=Path)
    args = parser.parse_args()
    native = args.native_summary.read_bytes()
    panel = json.loads((args.archive / "physical_panel.json").read_text())
    print(json.dumps(dict(native_sha256=hashlib.sha256(native).hexdigest(),
                          missed_occurrences=missed_occurrences(json.loads(native)),
                          earliness=audit(args.archive, panel)), indent=2))

"""Verify equal-budget visual memories and measure held-out coverage."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from collect_spread import BUDGET, RUNS, plan
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root, replica):
    """Load both logical arms, reusing the shared physical tape exactly once."""
    folder = root / f"replica_{replica}"
    source = root.parent / "action_model_native_20261130_r1" / "worker.py"
    raw = folder / "tapes.npz"
    receipt = json.loads((folder / "receipt.json").read_text())
    assert receipt["binding"] == [digest(root / "release.sha256"), digest(source), replica]
    assert receipt["files"] == {"tapes.npz": digest(raw)}
    with np.load(raw) as packet:
        arms = {}
        names = ("position", "rotation", "projection_input", "actions")
        for arm, expected in zip(("concentrated", "spread"), plan(replica), strict=True):
            tapes_ = []
            for i, (_, actions) in enumerate(expected):
                prefix = "concentrated_0" if arm == "spread" and i == 0 else f"{arm}_{i}"
                tape = {name: packet[f"{prefix}_{name}"] for name in names}
                assert np.array_equal(tape["actions"], actions)
                assert all(len(tape[name]) == BUDGET + 1 for name in names[:-1])
                tapes_.append(tape)
            arms[arm] = tapes_
        for name in names[:-1]:
            assert all(np.array_equal(arms["concentrated"][0][name][0], tape[name][0])
                       for tape in arms["concentrated"])
    return arms


def audit(train, probe, panel):
    localizer = PoseBelief(train, pose_key)
    graph = PoseModel(train)
    assert localizer.index == graph.index
    witness = set(zip(graph.rows, graph.successors, strict=True))
    solutions = []
    for item in panel:
        targets = np.asarray([target["position"] for target in item["targets"]])
        for choice in (0, 1):
            policy, _ = graph.solve(targets, choice)
            solutions.append((targets, policy[-1] >= 0))

    totals = dict(queries=0, goal_first=0, goal_support=0, pose_first=0, pose_support=0,
                  observed_successor=0, eligible_commands=0, supported_paths=0)
    for tape in probe:
        key = pose_key(tape["position"], tape["rotation"][:, 1], graph.width)
        states = np.asarray([graph.index.get(pos, -1) for pos in key])
        x = tape["projection_input"][:-1]
        neighbors = np.concatenate([localizer.visual_candidates(x[i:i + 32])
                                    for i in range(0, len(x), 32)])
        want = localizer.keys[neighbors]
        xy, yaw = tape["position"][:-1, :2], tape["rotation"][:-1, 1]
        dist = np.linalg.norm(want[:, :, :2] * graph.width - xy[:, None], axis=2)
        heading = np.abs((want[:, :, 2] * 15 - yaw[:, None] + 180) % 360 - 180)
        goal = dist <= 200
        pose = (dist <= 100) & (heading <= 20)
        totals["queries"] += len(x)
        totals["goal_first"] += int(goal[:, 0].sum())
        totals["goal_support"] += int(goal.any(axis=1).sum())
        totals["pose_first"] += int(pose[:, 0].sum())
        totals["pose_support"] += int(pose.any(axis=1).sum())
        totals["observed_successor"] += sum(
            (s * graph.actions + a, t) in witness for s, a, t in
            zip(states[:-1], tape["actions"], states[1:], strict=True)
        )
        for targets, supported in solutions:
            eligible = (np.linalg.norm(xy[:, None] - targets[None], axis=-1) > 200).all(axis=1)
            totals["eligible_commands"] += int(eligible.sum())
            totals["supported_paths"] += int((eligible & (states[:-1] >= 0) & supported[states[:-1]]).sum())
    return totals


def run(root, replicas):
    reference = root.parent / "occurrence_projection_20261203_r1"
    data = list(tapes(reference))
    train = [tape for block, tape in data if block < 44]
    probe = [tape for block, tape in data if block >= 44]
    panel = json.loads((root.parent / "occurrence_bank_20261203_r1/physical_panel.json").read_text())
    output = dict(release_sha256=digest(root / "release.sha256"), baseline=audit(train, probe, panel),
                  replicas={})
    for replica in replicas:
        additions = verify(root, replica)
        output["replicas"][replica] = {arm: audit(train + extra, probe, panel)
                                       for arm, extra in additions.items()}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.archive, [0] if args.pilot else RUNS), indent=2))

"""Verify matched focused collection and score its coverage of executed commands."""
import argparse
import json
from pathlib import Path

import numpy as np

from collect_policy import BUDGET, REPLICAS, plan
from pose_control import PoseModel
from score import tapes
from score_belief_control import run as score_control
from score_native_support import SpatialSupport, path_support
from score_route_order import read_packet
from score_spread import audit, digest


def verify(root, replica, centers):
    source = root.parent / "action_model_native_20261130_r1" / "worker.py"
    archive = root.parent / "occurrence_projection_20261203_r1"
    folder = root / f"replica_{replica}"
    receipt = json.loads((folder / "receipt.json").read_text())
    assert receipt["binding"] == [digest(root / "release.sha256"), digest(source),
                                  digest(archive / "release.sha256"), replica]
    assert receipt["files"] == {name: digest(folder / name) for name in ("tapes.npz", "targets.json")}
    expected = plan(replica, centers)
    assert json.loads((folder / "targets.json").read_text()) == [
        dict(seed=seed, center=center.tolist()) for seed, _, center in expected
    ]
    with np.load(folder / "tapes.npz") as packet:
        names = ("position", "rotation", "projection_input", "actions")
        arms = {arm: [{key: packet[f"{arm}_{i}_{key}"] for key in names} for i in range(len(expected))]
                for arm in ("uniform", "focused")}
        changes = 0
        for i, (_, actions, _) in enumerate(expected):
            uniform, focused = (arms[arm][i] for arm in ("uniform", "focused"))
            assert np.array_equal(uniform["actions"], actions)
            assert len(focused["actions"]) == BUDGET and np.isin(focused["actions"], np.arange(5)).all()
            for name in names[:-1]:
                assert len(uniform[name]) == len(focused[name]) == BUDGET + 1
                assert np.array_equal(uniform[name][0], focused[name][0])
            changes += int(np.count_nonzero(uniform["actions"] != focused["actions"]))
    return arms, changes


def observed_hops(graph, command_paths):
    result = {}
    for window in ("first16", "before_region"):
        counts = [path_support(path, graph)[window] for path in command_paths]
        result[window] = dict(total=sum(sum(row.values()) for row in counts),
                              observed=sum(row["graph/observed_at_some_heading"] +
                                           row["fallback/observed_at_some_heading"] for row in counts))
    return result


def run(root, replicas):
    source = root.parent / "occurrence_bank_20261203_r1"
    reference = root.parent / "occurrence_projection_20261203_r1"
    data = list(tapes(reference))
    train = [tape for block, tape in data if block < 44]
    probe = [tape for block, tape in data if block >= 44]
    centers = np.unique(PoseModel(train).position, axis=0)
    panel = json.loads((source / "physical_panel.json").read_text())
    paths = []
    for seed in range(847000, 847004):
        for goal in range(16):
            registered = score_control(source, goal, seed)
            paths.extend(p for p in read_packet(source / "pose_belief" / f"{goal}_{seed}",
                                                  registered["binding"])
                         if p["mode"] == "belief_graph" and not p["physical"]["already_inside"])
    assert len(paths) == 124
    original = SpatialSupport(train)
    result = dict(release_sha256=digest(root / "release.sha256"),
                  baseline=dict(archive=audit(train, probe, panel), native=observed_hops(original, paths)),
                  replicas={})
    for replica in replicas:
        arms, changes = verify(root, replica, centers)
        measurements = {}
        for arm, additions in arms.items():
            combined = SpatialSupport(train + additions)
            measurements[arm] = dict(archive=audit(train + additions, probe, panel),
                                     native=observed_hops(combined, paths))
        result["replicas"][replica] = dict(changed_actions=changes, arms=measurements)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve(), [0] if args.pilot else REPLICAS), indent=2))

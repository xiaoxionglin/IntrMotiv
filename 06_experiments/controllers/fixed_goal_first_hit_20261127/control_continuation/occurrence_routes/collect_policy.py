"""Collect matched reward-free data under self-issued goals and uniform actions."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np

from collect_spread import BUDGET, capture
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key
from recover import projection_inputs
from score import tapes

REPLICAS = range(4)


def plan(replica, centers):
    rng = np.random.default_rng([20261204, replica])
    return [(850000 + 10 * replica + i, rng.integers(5, size=BUDGET),
             centers[rng.integers(len(centers))]) for i in range(2)]


def policy(model, localizer, target):
    flags = np.where(np.linalg.norm(model.position - target, axis=1)
                     <= 200 - model.width / np.sqrt(2), 0, -1)
    _, values = model.solve_regions(flags, choice=0, horizon=BUDGET)
    valid = flags == -1
    belief = None

    def choose(view, previous_action, remaining, default):
        nonlocal belief
        emission = localizer.likelihood(localizer.visual_candidates(view)[0])
        belief = localizer.update(emission, belief, previous_action)
        estimate = (belief * valid) @ model.action_values(values[remaining - 1])
        return int(estimate.argmax()) if estimate.max() > 0 else default

    return choose


def run(root, replica):
    subprocess.run(["sha256sum", "--quiet", "-c", "release.sha256"], cwd=root, check=True)
    source = root.parent / "action_model_native_20261130_r1" / "worker.py"
    archive = root.parent / "occurrence_projection_20261203_r1"
    spec = importlib.util.spec_from_file_location("policy_source_worker", source)
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, study, _, _ = table.environment()
    binding = [table.digest(root / "release.sha256"), table.digest(source),
               table.digest(archive / "release.sha256"), replica]
    target = root / f"replica_{replica}"
    if target.exists():
        engine.authenticated_packet(target, binding)
        return
    train = [tape for block, tape in tapes(archive) if block < 44]
    model = PoseModel(train)
    localizer = PoseBelief(train, pose_key)
    assert model.index == localizer.index
    episodes = plan(replica, np.unique(model.position, axis=0))

    def execute(api, adapter, evaluator):
        arrays, signatures = {}, {}
        with projection_inputs(api["actor"]) as buffer:
            for arm in ("uniform", "focused"):
                for i, (seed, actions, point) in enumerate(episodes):
                    def check_start(current):
                        if seed in signatures:
                            if not evaluator._same_signature(signatures[seed], current):
                                raise ValueError("Collection arms differ at reset")
                        else:
                            signatures[seed] = current

                    choose = policy(model, localizer, point) if arm == "focused" else None
                    result = capture(api, seed, actions, check_start, buffer, action_policy=choose)
                    for name, value in result.items():
                        arrays[f"{arm}_{i}_{name}"] = value
        engine.gate_state(api, adapter, evaluator, study)
        with engine.packet(target) as tmp:
            np.savez_compressed(tmp / "tapes.npz", **arrays)
            engine.write(tmp / "targets.json", [dict(seed=seed, center=point.tolist())
                                                for seed, _, point in episodes])
            engine.write(tmp / "receipt.json", dict(binding=binding, files={
                name: table.digest(tmp / name) for name in ("tapes.npz", "targets.json")
            }))
        engine.authenticated_packet(target, binding)

    engine.native(table.WORK, study, execute)
    engine.authenticated_packet(target, binding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replica", type=int, choices=REPLICAS)
    args = parser.parse_args()
    run(Path.cwd(), args.replica)

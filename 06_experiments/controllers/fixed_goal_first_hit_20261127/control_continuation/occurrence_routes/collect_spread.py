"""Collect equal-action visual archives from concentrated or spread native starts."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np

from recover import projection_inputs

BUDGET = 256
RUNS = range(4)


def plan(replica):
    seed = 849000 + 4 * replica
    words = [np.random.default_rng([20261203, replica, index]).integers(5, size=BUDGET)
             for index in RUNS]
    concentrated = [(seed, word) for word in words]
    spread = [(seed + index, word) for index, word in enumerate(words)]
    return concentrated, spread


def capture(api, reset, actions, check_start, features, *, action_policy=None, goal=0, observe=None, pose_policy=None):
    if action_policy is not None and pose_policy is not None:
        raise ValueError("Choose one action callback")
    obs, state = api["fresh"](reset)
    check_start(api["signature"](obs, state))
    data = {"position": [], "rotation": [], "projection_input": []}
    executed = []
    for step in range(len(actions) + 1):
        _, core, state = api["encode"](obs, state, goal)
        if observe is not None:
            observe(step, core)
        position, rotation = api["pose"](obs)
        data["position"].append(np.asarray(position).reshape(-1).copy())
        data["rotation"].append(np.asarray(rotation).reshape(-1).copy())
        data["projection_input"].append(features.pop())
        if step < len(actions):
            action = int(actions[step])
            if action_policy is not None:
                action = action_policy(data["projection_input"][-1], executed[-1] if executed else None,
                                       len(actions) - step, action)
            if pose_policy is not None:
                action = pose_policy(data["position"][-1], data["rotation"][-1],
                                     len(actions) - step, action)
            executed.append(action)
            obs, done = api["advance"](action)
            if done:
                raise ValueError("Unexpected terminal in the fixed reward-free collection")
    return dict(actions=np.asarray(executed), **{name: np.stack(values) for name, values in data.items()})


def run(root, replica):
    subprocess.run(["sha256sum", "--quiet", "-c", "release.sha256"], cwd=root, check=True)
    source = root.parent / "action_model_native_20261130_r1" / "worker.py"
    spec = importlib.util.spec_from_file_location("spread_source_worker", source)
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, study, _, _ = table.environment()
    binding = [table.digest(root / "release.sha256"), table.digest(source), replica]
    target = root / f"replica_{replica}"
    if target.exists():
        engine.authenticated_packet(target, binding)
        return
    concentrated, spread = plan(replica)

    def execute(api, adapter, evaluator):
        signatures, arrays = {}, {}
        with projection_inputs(api["actor"]) as buffer:
            for arm, episodes in (("concentrated", concentrated), ("spread", spread)):
                for index, (seed, actions) in enumerate(episodes):
                    if arm == "spread" and index == 0:
                        continue

                    def check_start(current):
                        if seed in signatures:
                            if not evaluator._same_signature(signatures[seed], current):
                                raise ValueError("Repeated concentrated start failed exact signature parity")
                        else:
                            signatures[seed] = current

                    data = capture(api, seed, actions, check_start, buffer)
                    for name, value in data.items():
                        arrays[f"{arm}_{index}_{name}"] = value
        engine.gate_state(api, adapter, evaluator, study)
        with engine.packet(target) as tmp:
            np.savez_compressed(tmp / "tapes.npz", **arrays)
            engine.write(tmp / "receipt.json", dict(binding=binding, files={
                "tapes.npz": table.digest(tmp / "tapes.npz")
            }))
        engine.authenticated_packet(target, binding)

    engine.native(table.WORK, study, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replica", type=int, choices=RUNS)
    args = parser.parse_args()
    run(Path.cwd(), args.replica)

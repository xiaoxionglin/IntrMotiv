"""Collect matched reward-free action coverage through the sealed native evaluator."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess

import numpy as np

from branch_policy import BranchSampler
from pose_support import pose_key, tapes

BUDGET = 256
REPLICATES = range(4)
TAPES_PER_ARM = 2
ARMS = ("uniform", "targeted")


def training_tapes(source):
    return [tape for block, tape in tapes(source) if block < 44]


def seed_for(replica, tape):
    return 848000 + replica * 10 + tape


def observe(api, env_observation):
    pos, rot = api["pose"](env_observation)
    pos, rot = np.asarray(pos).reshape(-1).copy(), np.asarray(rot).reshape(-1).copy()
    return pos, rot


def trajectory(api, sampler, seed, targeted, check_start, action_policy=None):
    rng = np.random.default_rng([20261203, seed])
    obs, state = api["fresh"](seed)
    check_start(api["signature"](obs, state))
    pos, rot = observe(api, obs)
    positions, rotations, actions = [pos], [rot], []
    for _ in range(BUDGET):
        key = pose_key(pos[None], rot[1:2], 100)[0]
        order = rng.permutation(sampler.actions)
        if action_policy is None:
            action = sampler.choose(key, order, targeted=targeted)
        else:
            score = action_policy(np.array([*pos[:2], rot[1]]))
            action = int(order[np.argmax(score[order])])
        obs, ended = api["advance"](action)
        if ended:
            raise ValueError("Unexpected physical terminal during fixed-length exploration")
        sampler.observe(key, action)
        pos, rot = observe(api, obs)
        positions.append(pos)
        rotations.append(rot)
        actions.append(action)
    return dict(position=np.stack(positions), rotation=np.stack(rotations), actions=np.asarray(actions))


def run(work, replica, *, bridge_only=False):
    source = work.parent / "occurrence_bank_20261203_r1"
    subprocess.run(["sha256sum", "--quiet", "-c", "release.sha256"], cwd=work, check=True)
    spec = importlib.util.spec_from_file_location(
        "branch_source", work.parent / "action_model_native_20261130_r1/worker.py"
    )
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    historical = training_tapes(source)
    binding = [table.digest(work / "release.sha256"), table.digest(source / "release.sha256"), replica]
    controls = None
    action_policy = None
    if bridge_only:
        from bridge_actions import BridgeActions

        earlier = work.parent / "occurrence_branches_20261203_r1"
        control = earlier / f"replica_{replica}"
        engine.authenticated_packet(control, [table.digest(earlier / "release.sha256"),
                                              table.digest(source / "release.sha256"), replica])
        binding.append(table.digest(control / "receipt.json"))
        with np.load(control / "tapes.npz") as archive:
            controls = {k: archive[k][0].copy() for k in archive.files if k.endswith(("_position", "_rotation"))}
        graph = BridgeActions(historical)

        def action_policy(pose):
            return graph.policies(pose)["bridge"]

    dest = work / f"replica_{replica}"
    if dest.exists():
        engine.authenticated_packet(dest, binding)
        return

    def collect(api, adapter, evaluator):
        arrays = {}
        signatures = {}
        for arm in (("bridge",) if bridge_only else ARMS):
            sampler = BranchSampler()
            for tape in historical:
                keys = pose_key(tape["position"], tape["rotation"][:, 1], 100)
                for key, action in zip(keys, tape["actions"]):
                    sampler.observe(key, int(action))
            for t in range(TAPES_PER_ARM):
                seed = seed_for(replica, t)

                def check_start(current):
                    if seed not in signatures:
                        signatures[seed] = current
                    elif not evaluator._same_signature(current, signatures[seed]):
                        raise ValueError("Exploration starts differ between arms")

                data = trajectory(api, sampler, seed, arm == "targeted", check_start, action_policy)
                if controls is not None:
                    for key in ("position", "rotation"):
                        assert all(np.array_equal(data[key][0], controls[f"{a}_{t}_{key}"]) for a in ARMS)
                for k, v in data.items():
                    arrays[f"{arm}_{t}_{k}"] = v
        engine.gate_state(api, adapter, evaluator, plan)
        with engine.packet(dest) as tmp:
            np.savez_compressed(tmp / "tapes.npz", **arrays)
            engine.write(tmp / "receipt.json", dict(binding=binding, files={
                "tapes.npz": table.digest(tmp / "tapes.npz")}))
        engine.authenticated_packet(dest, binding)

    engine.native(table.WORK, plan, collect)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replica", type=int, choices=REPLICATES)
    parser.add_argument("--bridge-only", action="store_true")
    args = parser.parse_args()
    run(Path.cwd(), args.replica, bridge_only=args.bridge_only)

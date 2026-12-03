"""Collect equal-budget exact replay and uniform reward-free tapes."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess

import numpy as np

from collect_spread import capture
from endpoint_prospective import start_digest
from recover import projection_inputs
from score_early_belief import run as score_pair
from score_route_order import read_packet


BUDGET = 128
REPLICAS = tuple(range(4))
ARMS = ("replay", "uniform")


def plan(replica, pilot=False):
    commands = [(code // 2, code % 2) for code in range(replica, 32, len(REPLICAS))]
    if pilot:
        return commands[:1]
    return commands[1:] if replica == 0 else commands


def uniform_word(replica, goal, choice):
    return np.random.default_rng([20261204, 128, replica, goal, choice]).integers(5, size=BUDGET)


def run(root, replica, pilot=False):
    root = root.resolve()
    subprocess.run(["sha256sum", "--quiet", "-c", "release.sha256"], cwd=root, check=True)
    source = root.parent / "action_model_native_20261130_r1/worker.py"
    archive = root.parent / "occurrence_bank_20261203_r1"
    spec = importlib.util.spec_from_file_location("endpoint_replay_worker", source)
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, study, _, _ = table.environment()
    parent_release = table.digest(archive / "arrival_events_native_r1.sha256")
    binding = [table.digest(root / "release.sha256"), table.digest(source), parent_release, replica, pilot]
    folder = root / ("pilot" if pilot else f"replica_{replica}")
    if folder.exists():
        engine.authenticated_packet(folder, binding)
        return
    seed = 847000 + replica

    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes

    def execute(api, adapter, evaluator):
        arrays, commands = {}, []
        reference = None

        def check_start(current):
            nonlocal reference
            if reference is None:
                reference = current
            elif not evaluator._same_signature(reference, current):
                raise ValueError(f"Collected histories disagree on reset {seed}")

        for goal, choice in plan(replica, pilot):
            score = score_pair(archive, goal, seed, "arrival_events")
            path = read_packet(archive / "arrival_events" / f"{goal}_{seed}", score["binding"])[-2+choice]
            assert path["mode"] == "arrival_events_graph" and path["choice"] == choice
            assert len(path["actions"]) == BUDGET and not path["native_done"]

            def check_winner(t, core):
                winner, _ = state_codes(core.detach().cpu().numpy(), 16, 71)
                if int(winner[0]) != path["winners"][t]:
                    raise ValueError("Replayed DG observation differs from the sealed path")

            with projection_inputs(api["actor"]) as buffer:
                replay = capture(api, seed, path["actions"], check_start, buffer,
                                 goal=goal, observe=check_winner)
                uniform = capture(api, seed, uniform_word(replica, goal, choice), check_start, buffer, goal=goal)
            if not np.array_equal(replay["position"][:, :2], path["position"]):
                raise ValueError("Replayed physical positions differ from the sealed path")
            commands.append(dict(goal=goal, choice=choice,
                                 path_sha256=table.digest(archive / "arrival_events" / f"{goal}_{seed}" / "paths.json")))
            for arm, tape in zip(ARMS, (replay, uniform), strict=True):
                for name, value in tape.items():
                    arrays[f"{arm}_{goal}_{choice}_{name}"] = value
        engine.gate_state(api, adapter, evaluator, study)
        with engine.packet(folder) as tmp:
            np.savez_compressed(tmp / "tapes.npz", **arrays)
            engine.write(tmp / "commands.json", dict(seed=seed, start_sha256=start_digest(reference),
                                                     commands=commands))
            engine.write(tmp / "receipt.json", dict(binding=binding, files={
                name: table.digest(tmp / name) for name in ("tapes.npz", "commands.json")
            }))

    engine.native(table.WORK, study, execute)
    engine.authenticated_packet(folder, binding)


if __name__ == "__main__":
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Requires a Slurm allocation")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replica", type=int, choices=REPLICAS)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(Path.cwd(), args.replica, args.pilot)

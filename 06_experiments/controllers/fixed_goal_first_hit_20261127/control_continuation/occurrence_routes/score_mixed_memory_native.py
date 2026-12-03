"""Compare two equal-budget mixed-memory workers in native DMLab."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from collect_spread import capture
from endpoint_prospective import start_digest
from recover import projection_inputs
from rollout import arrival
from score_endpoint_memory import run as score_pair
from score_endpoint_prospective import read as read_original
from score_memory_divergence import action, first_change, load_endpoint_memory
from score_route_order import digest, read_packet


ARMS = ("replay", "mixed_0", "mixed_1")


def run(root, goal, seeds):
    release = root / "mixed_memory_native_r1.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", release.name], cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "mixed_memory_source", root.parent / "action_model_native_20261130_r1/worker.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes

    points, models, localizers, plans, fallback = load_endpoint_memory(root, goal, ARMS)
    rows = []

    def execute(api, adapter, evaluator):
        for seed in seeds:
            sealed = score_pair(root, goal, seed)
            source = root / "endpoint_memory" / f"{goal}_{seed}"
            paths = read_packet(source, sealed["binding"])
            reference = read_original(root, goal, seed, points)
            for choice in (0, 1):
                old = [p for p in paths if p["choice"] == choice]
                replay = old[1]
                assert len(replay["actions"]) == 128 and not replay["native_done"]
                outcomes = {}
                for i, arm in enumerate(ARMS):
                    graph, continuation = plans[i][choice]
                    localizer = localizers[i]
                    belief = None
                    winners, details = [], []

                    def verify_start(signature):
                        assert start_digest(signature) == reference[choice]["start_sha256"]

                    def observe(_, core):
                        winner, detail = state_codes(core.detach().cpu().numpy(), 16, 71)
                        winners.append(int(winner[0]))
                        details.append(int(detail[0]))

                    def decide(feature, previous, remaining, _):
                        nonlocal belief
                        candidates = localizer.visual_candidates(feature.astype(np.float32))[0]
                        belief = localizer.update(localizer.likelihood(candidates), belief, previous)
                        q = graph.action_values(continuation[remaining - 1])[:models[i].size]
                        return action(belief @ q, fallback[details[-1], goal])

                    with projection_inputs(api["actor"]) as buffer:
                        tape = capture(api, seed, replay["actions"], verify_start, buffer,
                                       goal=goal, observe=observe, action_policy=decide)
                    actions = tape["actions"].tolist()
                    if arm == "replay":
                        assert actions == replay["actions"] and winners == replay["winners"]
                        assert np.array_equal(tape["position"][:, :2], replay["position"])
                    difference = first_change(actions, replay["actions"])
                    common = 129 if difference is None else difference + 1
                    assert np.array_equal(tape["position"][:common, :2], replay["position"][:common])
                    assert winners[:common] == replay["winners"][:common]
                    physical = arrival(dict(position=tape["position"][:, :2].tolist()), points)
                    assert physical["already_inside"] == replay["physical"]["already_inside"]
                    outcomes[arm] = dict(physical=physical, changed_actions=sum(
                        a != b for a, b in zip(actions, replay["actions"], strict=True)))
                rows.append(dict(goal=goal, seed=seed, choice=choice, source=digest(source / "paths.json"),
                                 sealed={p["mode"]: p["physical"]["times"] for p in old}, outcomes=outcomes))
        engine.gate_state(api, adapter, evaluator, plan)

    engine.native(table.WORK, plan, execute)
    return dict(release=digest(release), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", type=int, choices=(0, 2, 13))
    parser.add_argument("seeds", nargs="+", type=int, choices=range(847004, 847012))
    args = parser.parse_args()
    root = Path.cwd()
    result = run(root, args.goal, args.seeds)
    target = root / "mixed_memory_native_r1" / f"report_{args.goal}_{args.seeds[0]}.json"
    temporary = target.with_suffix(f".{os.environ['SLURM_JOB_ID']}.tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)

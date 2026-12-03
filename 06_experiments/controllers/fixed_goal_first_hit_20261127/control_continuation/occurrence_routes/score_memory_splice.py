"""Change only the first divergent action in opposite directions and score arrival."""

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


def splice_action(recommendation, step, fork, archived, substitute):
    if step <= fork and recommendation != archived[step]:
        raise ValueError(f"Native recommendation changed before the intervention at step {step}")
    return substitute if step == fork else recommendation


def run(root, seed):
    release = root / "memory_splice_native_r1.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", release.name], cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "memory_splice_worker", root.parent / "action_model_native_20261130_r1/worker.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes

    goal, choice = 2, 1
    points, models, localizers, values, fallback = load_endpoint_memory(root, goal)
    verified = score_pair(root, goal, seed)
    source = root / "endpoint_memory" / f"{goal}_{seed}"
    paths = read_packet(source, verified["binding"])
    original, augmented = paths[choice], paths[-2 + choice]
    reference = read_original(root, goal, seed, points)[choice]
    assert original["physical"]["times"][choice] is not None
    assert augmented["physical"]["times"][choice] is None
    fork = first_change(original["actions"], augmented["actions"])
    assert fork is not None
    assert original["position"][:fork + 1] == augmented["position"][:fork + 1]
    result = []

    def execute(api, adapter, evaluator):
        for i, (controller, donor) in enumerate(((original, augmented), (augmented, original))):
            assert len(controller["actions"]) == 128 and not controller["native_done"]
            graph, continuation = values[i][choice]
            localizer = localizers[i]
            belief = None
            details = []
            positions = controller["position"]

            def verify_start(signature):
                assert start_digest(signature) == reference["start_sha256"]

            def observe(t, core):
                winner, detail = state_codes(core.detach().cpu().numpy(), 16, 71)
                if t <= fork:
                    assert int(winner[0]) == controller["winners"][t]
                details.append(int(detail[0]))

            def decide(feature, previous, remaining, _):
                nonlocal belief
                step = 128 - remaining
                candidates = localizer.visual_candidates(feature.astype(np.float32))[0]
                belief = localizer.update(localizer.likelihood(candidates), belief, previous)
                estimate = belief @ graph.action_values(continuation[remaining - 1])[:models[i].size]
                recommendation = action(estimate, fallback[details[-1], goal])
                return splice_action(recommendation, step, fork, controller["actions"], donor["actions"][fork])

            with projection_inputs(api["actor"]) as buffer:
                tape = capture(api, seed, controller["actions"], verify_start, buffer,
                               goal=goal, observe=observe, action_policy=decide)
            assert np.array_equal(tape["position"][:fork + 1, :2], positions[:fork + 1])
            assert tape["actions"][:fork].tolist() == controller["actions"][:fork]
            assert tape["actions"][fork] == donor["actions"][fork] != controller["actions"][fork]
            path = dict(position=tape["position"][:, :2].tolist(), actions=tape["actions"].tolist())
            result.append(dict(controller=controller["mode"], donor=donor["mode"],
                               original_times=controller["physical"]["times"],
                               changed_actions_after_fork=int(sum(x != y for x, y in zip(
                                   path["actions"][fork + 1:], controller["actions"][fork + 1:], strict=True))),
                               physical=arrival(path, points), **path))
        engine.gate_state(api, adapter, evaluator, plan)

    engine.native(table.WORK, plan, execute)
    return dict(release=digest(release), source=digest(source / "paths.json"), seed=seed, goal=goal, choice=choice,
                decision=fork + 1, rows=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int, choices=(847010, 847011))
    args = parser.parse_args()
    root = Path.cwd()
    result = run(root, args.seed)
    target = root / "memory_splice_native_r1" / f"report_{args.seed}.json"
    temporary = target.with_suffix(f".{os.environ['SLURM_JOB_ID']}.tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)

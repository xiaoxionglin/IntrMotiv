"""Execute adaptive raw-value dispatch from authenticated native resets."""

import argparse
from collections import Counter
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
from score_endpoint_memory_panel import MODES
from score_endpoint_prospective import read as read_original
from score_memory_divergence import load_endpoint_memory, first_change
from score_route_order import digest, read_packet
from worker_evidence import choose_action


def run(root, goal, seeds):
    release = root / "raw_worker_native_r1.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", release.name], cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "raw_worker_source", root.parent / "action_model_native_20261130_r1/worker.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes

    points, models, localizers, plans, fallback = load_endpoint_memory(root, goal, (None, "replay", "uniform"))
    originals = [json.loads((root / "memory_reset_value_native_r1" / f"report_{seed}.json").read_text())
                 for seed in (847004, 847008)]
    assert len({report["release"] for report in originals}) == 1
    assert originals[0]["release"] == digest(root / "memory_reset_value_native_r1.sha256")
    initial_values = {row["seed"]: row["values"] for report in originals for row in report["rows"]}
    report = []

    def execute(api, adapter, evaluator):
        for seed in seeds:
            sealed = score_pair(root, goal, seed)
            source = root / "endpoint_memory" / f"{goal}_{seed}"
            paths = read_packet(source, sealed["binding"])
            reference = read_original(root, goal, seed, points)
            for choice in (0, 1):
                old = [p for p in paths if p["choice"] == choice]
                assert [p["mode"] for p in old] == list(MODES)
                assert all(len(p["actions"]) == 128 and not p["native_done"] for p in old)
                priors = [None] * 3
                details, winners, chosen = [], [], []

                def verify_start(signature):
                    assert start_digest(signature) == reference[choice]["start_sha256"]

                def observe(_, core):
                    winner, detail = state_codes(core.detach().cpu().numpy(), 16, 71)
                    winners.append(int(winner[0]))
                    details.append(int(detail[0]))

                def decide(feature, previous, remaining, _):
                    scores = []
                    for i, (model, localizer) in enumerate(zip(models, localizers, strict=True)):
                        candidates = localizer.visual_candidates(feature.astype(np.float32))[0]
                        priors[i] = localizer.update(localizer.likelihood(candidates), priors[i], previous)
                        graph, continuation = plans[i][choice]
                        values = graph.action_values(continuation[remaining - 1])[:model.size]
                        scores.append(priors[i] @ values)
                    scores = np.asarray(scores)
                    if remaining == 128:
                        expected = [initial_values[seed][mode][2 * goal + choice] for mode in MODES]
                        np.testing.assert_allclose(scores.max(axis=-1), expected, atol=1e-10, rtol=0.)
                    action, worker = choose_action(scores, np.ones(3), fallback[details[-1], goal])
                    chosen.append(int(worker))
                    return int(action)

                with projection_inputs(api["actor"]) as buffer:
                    tape = capture(api, seed, old[1]["actions"], verify_start, buffer,
                                   goal=goal, observe=observe, action_policy=decide)
                static = old[chosen[0]]
                observed_actions = tape["actions"].tolist()
                difference = first_change(observed_actions, static["actions"])
                common = 129 if difference is None else difference + 1
                assert np.array_equal(tape["position"][:common, :2], static["position"][:common])
                assert winners[:common] == static["winners"][:common]
                assert observed_actions[0] == static["actions"][0]
                times = arrival(dict(position=tape["position"][:, :2].tolist()), points)
                assert times["already_inside"] == static["physical"]["already_inside"]
                report.append(dict(seed=seed, goal=goal, choice=choice, source=digest(source / "paths.json"),
                                   rows={p["mode"]: p["physical"]["times"] for p in old},
                                   static_worker=static["mode"], dynamic=times,
                                   workers={MODES[i]: count for i, count in Counter(chosen).items()},
                                   switches=sum(a != b for a, b in zip(chosen, chosen[1:])),
                                   first_changed_decision=None if difference is None else difference + 1))
        engine.gate_state(api, adapter, evaluator, plan)

    engine.native(table.WORK, plan, execute)
    return dict(release=digest(release), rows=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", type=int, choices=(0, 2, 13))
    parser.add_argument("seeds", nargs="+", type=int, choices=range(847004, 847008))
    args = parser.parse_args()
    root = Path.cwd()
    result = run(root, args.goal, args.seeds)
    target = root / "raw_worker_native_r1" / f"report_{args.goal}_{args.seeds[0]}.json"
    temporary = target.with_suffix(f".{os.environ['SLURM_JOB_ID']}.tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)

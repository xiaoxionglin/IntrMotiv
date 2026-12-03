"""Measure hypothetical first stops on exact replays of sealed goal paths."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from arrival_view_history import history_features, predict_arrival, votes
from score_early_belief import run as score_pair
from score_route_order import read_packet


def stops(probability, distance, thresholds=(.1, .5, .9)):
    within = distance <= 200
    reached = np.flatnonzero(within)
    first = int(reached[0]) if len(reached) else None
    result = {}
    for cutoff in thresholds:
        alarms = np.flatnonzero(probability >= cutoff)
        step = int(alarms[0]) if len(alarms) else None
        result[str(cutoff)] = dict(step=step, correct=step is not None and bool(within[step]))
    return dict(first_physical=first, decisions=len(probability), stops=result)


def run(root, goal, seed, variant="arrival_events"):
    name = "arrival_view_replay" if variant == "arrival_events" else "arrival_view_replay_tight"
    release = root / f"{name}_native_r1"
    subprocess.run(["sha256sum", "--quiet", "-c", release.with_suffix(".sha256")],
                   cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "arrival_view_source_worker", root.parent / "action_model_native_20261130_r1/worker.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()

    from collect_branches import training_tapes
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes
    from pose_belief import PoseBelief
    from pose_support import pose_key
    from recover import projection_inputs
    from score_arrival_view_history import membership

    packet = score_pair(root, goal, seed, variant)
    original = read_packet(root / variant / f"{goal}_{seed}", packet["binding"])[-2:]
    parameters = json.loads((release / "fit.json").read_text())["parameters"]["4"]
    panel = json.loads((root / "physical_panel.json").read_text())
    centers = np.asarray([target["position"] for entry in panel for target in entry["targets"]])
    training = list(training_tapes(root.parent / "occurrence_projection_20261203_r1"))
    localizer = PoseBelief(training, pose_key)
    labels = np.concatenate([membership(tape, centers) for tape in training])
    result = []

    def execute(api, adapter, evaluator):
        signature = None
        for path in original:
            obs, state = api["fresh"](seed)
            current = api["signature"](obs, state)
            if signature is None:
                signature = current
            else:
                assert evaluator._same_signature(signature, current)
            done, views = False, []
            with projection_inputs(api["actor"]) as buffer:
                for t, previous in enumerate(path["position"]):
                    _, core, state = api["encode"](obs, state, goal)
                    winner, _ = state_codes(core.detach().cpu().numpy(), 16, 71)
                    assert int(winner[0]) == path["winners"][t]
                    pose, _ = api["pose"](obs)
                    assert np.asarray(pose).reshape(-1)[:2].tolist() == previous
                    views.append(buffer.pop().astype(np.float32))
                    if t < len(path["actions"]):
                        obs, done = api["advance"](path["actions"][t])
                        if done:
                            assert t == len(path["position"]) - 1
                            break
            assert done == path["native_done"]
            candidates, _ = localizer.visual_neighbors(np.asarray(views))
            features = history_features(votes(candidates, labels), 4)
            target = 2 * goal + path["choice"]
            probability = predict_arrival(parameters, features)[:, target]
            distance = np.linalg.norm(np.asarray(path["position"]) - centers[target], axis=1)
            result.append(dict(choice=path["choice"], **stops(probability, distance)))
        engine.gate_state(api, adapter, evaluator, plan)

    engine.native(table.WORK, plan, execute)
    return dict(goal=goal, seed=seed, variant=variant, exact_replay=True, rows=result,
                fit_sha256=table.digest(release / "fit.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", type=int, choices=(0, 4, 13))
    parser.add_argument("seed", type=int, choices=[847000])
    parser.add_argument("--variant", choices=("arrival_events", "tight_endpoint"), default="arrival_events")
    args = parser.parse_args()
    root = Path.cwd()
    result = run(root, args.goal, args.seed, args.variant)
    name = "arrival_view_replay" if args.variant == "arrival_events" else "arrival_view_replay_tight"
    base = root / f"{name}_{args.goal}_{args.seed}"
    tmp = base.with_suffix(f".{os.environ['SLURM_JOB_ID']}.tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(base.with_suffix(".json"))

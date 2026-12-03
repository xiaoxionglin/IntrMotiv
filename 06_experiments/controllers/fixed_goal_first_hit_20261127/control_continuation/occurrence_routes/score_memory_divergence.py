"""Explain the first changed action under identical observed DMLab histories."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from align_belief import align_belief
from arrival_events import ArrivalEvents
from collect_branches import training_tapes
from collect_spread import capture
from endpoint_prospective import start_digest
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key
from recover import projection_inputs
from score_endpoint_memory import run as score_pair
from score_endpoint_prospective import read as read_original
from score_endpoint_replay import load_supplements
from score_route_order import digest, read_packet


def first_change(a, b):
    return next((t for t, (left, right) in enumerate(zip(a, b)) if left != right), None)


def action(values, fallback):
    return int(values.argmax()) if values.max() > 0 else int(fallback)


def replay_belief(localizer, tape):
    prior = None
    for t, nodes in enumerate(localizer.visual_candidates(tape["projection_input"])):
        emission = localizer.likelihood(nodes)
        previous = int(tape["actions"][t - 1]) if t else None
        prior = localizer.update(emission, prior, previous)
    return prior


def load_endpoint_memory(root, goal, arms=(None, "uniform")):
    panel = json.loads((root / "physical_panel.json").read_text())
    points = [t["position"] for t in panel[goal]["targets"]]
    archived = training_tapes(root)
    visual = training_tapes(root.parent / "occurrence_projection_20261203_r1")
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    supplements = load_supplements(collection)
    if any(arm in ("mixed_0", "mixed_1") for arm in arms):
        from mixed_endpoint_memory import mix_supplements

        supplements.update(mix_supplements(supplements))
    if "union" in arms:
        supplements["union"] = supplements["replay"] + supplements["uniform"]
    additions = [supplements[arm] if arm is not None else [] for arm in arms]
    models = [PoseModel(archived + part) for part in additions]
    localizers = [PoseBelief(visual + part, pose_key) for part in additions]
    assert all(model.index == localizer.index for model, localizer in zip(models, localizers, strict=True))
    values = [[ArrivalEvents(model, archived + part).solve(points, choice, arrival_slack=True)
               for choice in (0, 1)]
              for model, part in zip(models, additions, strict=True)]
    with np.load(root.parent / "membership_prospective_all_20261201_r1/corrected.npz") as fit:
        fallback = fit["planned_action"]
    return points, models, localizers, values, fallback


def run(root, seeds):
    release = root / "memory_divergence_native_r1.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", release.name], cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "memory_divergence_worker", root.parent / "action_model_native_20261130_r1/worker.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes

    goal = 2
    points, models, localizers, values, fallback = load_endpoint_memory(root, goal)
    transfers = [[align_belief(localizer.index, model.index) for model in models] for localizer in localizers]
    report = []

    def execute(api, adapter, evaluator):
        for seed in seeds:
            verification = score_pair(root, goal, seed)
            source = root / "endpoint_memory" / f"{goal}_{seed}"
            paths = read_packet(source, verification["binding"])
            reference = read_original(root, goal, seed, points)
            for original, augmented in zip(paths[:2], paths[-2:], strict=True):
                choice = original["choice"]
                step = first_change(original["actions"], augmented["actions"])
                if step is None:
                    assert original["actions"] == augmented["actions"]
                    report.append(dict(seed=seed, choice=choice, first_difference=None))
                    continue
                details = []

                def verify_start(signature):
                    assert start_digest(signature) == reference[choice]["start_sha256"]

                def verify_winner(t, core):
                    winner, detail = state_codes(core.detach().cpu().numpy(), 16, 71)
                    assert int(winner[0]) == original["winners"][t] == augmented["winners"][t]
                    details.append(int(detail[0]))

                with projection_inputs(api["actor"]) as buffer:
                    tape = capture(api, seed, original["actions"][:step], verify_start, buffer,
                                   goal=goal, observe=verify_winner)
                assert np.array_equal(tape["position"][:, :2], original["position"][:step + 1])
                assert original["position"][:step + 1] == augmented["position"][:step + 1]
                pos, yaw = tape["position"][-1:], tape["rotation"][-1:, 1]
                key, = pose_key(pos, yaw, 100)
                priors = [replay_belief(localizer, tape) for localizer in localizers]
                default = fallback[details[-1], goal]
                oracle, rows = [], []
                for i, model in enumerate(models):
                    graph, continuation = values[i][choice]
                    q = graph.action_values(continuation[127 - step])[:model.size]
                    true_id = model.index.get(key)
                    oracle.append(None if true_id is None else q[true_id].tolist())
                    for j, prior in enumerate(priors):
                        expected = transfers[j][i](prior) @ q
                        bin_id = localizers[j].index.get(key)
                        rows.append(dict(planner=i, filter=j, decision=action(expected, default),
                                         q=expected.tolist(), true_bin_mass=0. if bin_id is None else float(prior[bin_id])))
                assert rows[0]["decision"] == original["actions"][step]
                assert rows[-1]["decision"] == augmented["actions"][step]
                report.append(dict(seed=seed, choice=choice, first_difference=step + 1, pose=[int(v) for v in key],
                                   original_times=original["physical"]["times"],
                                   augmented_times=augmented["physical"]["times"],
                                   archived_path_sha256=digest(source / "paths.json"),
                                   true_pose_q=oracle, decisions=rows))
        engine.gate_state(api, adapter, evaluator, plan)

    engine.native(table.WORK, plan, execute)
    return dict(release=digest(release), rows=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="+", type=int, choices=range(847005, 847012))
    args = parser.parse_args()
    root = Path.cwd()
    result = run(root, args.seeds)
    destination = root / "memory_divergence_native_r1" / f"report_{args.seeds[0]}.json"
    temporary = destination.with_suffix(f".{os.environ['SLURM_JOB_ID']}.tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(destination)

"""Sample matched reset views and score all three frozen workers without movement."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess

from arrival_events import ArrivalEvents
from collect_branches import training_tapes
from collect_spread import capture
from endpoint_prospective import CONFIRMATION_SEEDS, start_digest
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key
from recover import projection_inputs
from score_endpoint_memory_panel import MODES
from score_endpoint_prospective import read as read_original
from score_endpoint_replay import collection_binding, load_supplements
from score_route_order import digest


def run(root, seeds):
    release = root / "memory_reset_value_native_r1.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", release.name], cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "memory_reset_value_worker", root.parent / "action_model_native_20261130_r1/worker.py")
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    additions = load_supplements(collection)
    archives = ([], additions["replay"], additions["uniform"])
    visual = training_tapes(root.parent / "occurrence_projection_20261203_r1")
    recorded = training_tapes(root)
    targets = [[target["position"] for target in entry["targets"]]
               for entry in json.loads((root / "physical_panel.json").read_text())]
    models = [PoseModel(recorded + data) for data in archives]
    localizers = [PoseBelief(visual + data, pose_key) for data in archives]
    assert all(model.index == localizer.index for model, localizer in zip(models, localizers, strict=True))
    values = {}
    for mode, model, data in zip(MODES, models, archives, strict=True):
        events = ArrivalEvents(model, recorded + data)
        values[mode] = []
        for points in targets:
            for choice in (0, 1):
                graph, continuation = events.solve(points, choice, arrival_slack=True)
                values[mode].append(graph.action_values(continuation[-2])[:model.size])
    rows = []

    def execute(api, adapter, evaluator):
        for seed in seeds:
            reference = read_original(root, 0, seed, targets[0])[0]
            fingerprint = reference["start_sha256"]

            def verify_start(signature):
                assert start_digest(signature) == fingerprint

            with projection_inputs(api["actor"]) as buffer:
                tape = capture(api, seed, [], verify_start, buffer)
            assert tape["position"][0, :2].tolist() == reference["position"][0]
            feature = tape["projection_input"][0]
            estimate = {}
            for mode, localizer in zip(MODES, localizers, strict=True):
                emission = localizer.likelihood(localizer.visual_candidates(feature)[0])
                posterior = localizer.update(emission)
                estimate[mode] = [float((posterior @ q).max()) for q in values[mode]]
            rows.append(dict(seed=seed, start_sha256=fingerprint, values=estimate))
        engine.gate_state(api, adapter, evaluator, plan)

    engine.native(table.WORK, plan, execute)
    return dict(release=digest(release), collection=collection_binding(collection), rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seeds", nargs="+", type=int, choices=CONFIRMATION_SEEDS)
    args = parser.parse_args()
    root = Path.cwd()
    result = run(root, args.seeds)
    target = root / "memory_reset_value_native_r1" / f"report_{args.seeds[0]}.json"
    temporary = target.with_suffix(f".{os.environ['SLURM_JOB_ID']}.tmp")
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(target)

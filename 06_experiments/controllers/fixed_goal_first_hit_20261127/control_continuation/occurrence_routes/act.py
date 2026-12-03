"""Execute matched occurrence commands with the authenticated frozen DMLab worker."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from bank import OccurrenceBank
from rollout import arrival, drive
from score import tapes
from target import with_occurrence


def run(root, goal, seed):
    if not 847000 <= seed < 847016:
        raise ValueError("Unregistered reset seed")
    member_release = root.parent / "membership_prospective_all_20261201_r1"
    subprocess.run(["sha256sum", "--quiet", "-c", "release.sha256"], cwd=member_release, check=True)
    subprocess.run(["sha256sum", "--quiet", "-c", "execution.sha256"], cwd=root, check=True)
    spec = importlib.util.spec_from_file_location(
        "occurrence_source_worker", root.parent / "action_model_native_20261130_r1/worker.py"
    )
    table = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(table)
    engine, plan, _, _ = table.environment()
    sys.path.insert(0, str(member_release))
    from membership import MembershipRoutes
    from policy import future_hits
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes

    target_entry = json.loads((root / "physical_panel.json").read_text())[goal]
    targets = target_entry["targets"]
    if target_entry["goal"] != goal or len(targets) != 2:
        raise ValueError("This DG has no registered pair of occurrences")
    points = [t["position"] for t in targets]
    if np.linalg.norm(np.subtract(*points)) <= 400:
        raise ValueError("Physical command neighborhoods overlap")
    library = OccurrenceBank((data for _, data in tapes(root)), MembershipRoutes)
    with np.load(member_release / "corrected.npz") as fit:
        fallback = fit["planned_action"]
    destination = root / "execution" / f"{goal}_{seed}"
    destination.parent.mkdir(exist_ok=True)
    binding = [table.digest(root / "execution.sha256"), table.digest(root / "physical_panel.json"),
               table.digest(member_release / "release.sha256"), goal, seed]
    if destination.exists():
        engine.authenticated_packet(destination, binding)
        return

    def execute(api, adapter, evaluator):
        paths = []
        signature = None

        def verify_start(current):
            nonlocal signature
            if signature is None:
                signature = current
            elif not evaluator._same_signature(signature, current):
                raise ValueError("Physical or recurrent reset differs between policies")

        for mode, choice in [("identity", 0), ("sensory", 0), ("sensory", 1),
                             ("physical", 0), ("physical", 1)]:
            if mode != "identity":
                library.routes.times = with_occurrence(
                    library.identity_times, library.winner, library.terminal, goal,
                    library.label(targets, choice, mode), future_hits,
                )
            path = drive(api, library, state_codes, goal, fallback, seed, common_start=verify_start)
            paths.append(dict(mode=mode, choice=choice, physical=arrival(path, points), **path))
        engine.gate_state(api, adapter, evaluator, plan)
        with engine.packet(destination) as tmp:
            engine.write(tmp / "paths.json", paths)
            engine.write(tmp / "receipt.json", dict(binding=binding, files={
                "paths.json": table.digest(tmp / "paths.json")}))
        engine.authenticated_packet(destination, binding)

    engine.native(table.WORK, plan, execute)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("goal", type=int, choices=range(16))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    run(Path.cwd(), args.goal, args.seed)

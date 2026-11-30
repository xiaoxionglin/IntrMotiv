"""Execute the frozen table on original and new exact C05 starts on an allocated node."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

WORK = Path(__file__).resolve().parent
SPACE = Path("/work/classic/fr_xl1014-corridor-geometry")
BASE = SPACE / "IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127"
RECOVERY = BASE / "command_recovery_v2_s13_s14"
GOALS = list(range(16))
POLICIES = ("one_step", "planned", "blind")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(f.read()).hexdigest()


def environment():
    """Only the two new modules precede the original, hash-checked engine on its package path."""
    if not WORK.is_relative_to(SPACE) or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run native DMLab in a NEMO2 workspace Slurm job")
    subprocess.run(["sha256sum", "--quiet", "-c", "files.sha256"], check=True, cwd=WORK)
    import hpc_runs.first_hit_control as package
    package.__path__.insert(0, str(WORK / "overlay"))
    spec = importlib.util.spec_from_file_location("exact_recovery", RECOVERY / "adapter.py")
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    reference = engine.checked_plan(RECOVERY / "work")
    report = read(WORK / "report.json")
    manifest = read(Path(reference["reference"]) / "pre_run_manifest.json")
    if (digest(WORK / "policy.npz") != report["policy_sha256"] or
            digest(WORK / "overlay/randomized_action_probe.py") != report["source_sha256"] or
            report["checkpoint_sha256"] != manifest["source_checkpoint_sha256"] or
            report["replay_sha256"] != "765738a4a98a6f81a7cdef84208f2a27991a9202051ed36966382cfc134e2b73"):
        raise ValueError("Table or fit provenance differs from C05 replay and donor")
    return engine, reference, report, manifest


def discover():
    engine, reference, _, manifest = environment()
    with engine.lock(WORK, "discovery"):
        binding = [digest(WORK / "files.sha256")]
        dest = WORK / "starts"
        if dest.exists():
            engine.authenticated_packet(dest, binding)
            return
        config = read(Path(reference["run_dir"]) / "config.json")
        overrides = dict(manifest["evaluation_overrides"], dmlab_level_cache_path=str(WORK / "cache"))
        loader = WORK / "loader/config.json"
        loader.parent.mkdir(exist_ok=True)
        if loader.exists() and read(loader) != dict(config, **overrides):
            raise ValueError("Existing loader has different overrides")
        loader.write_text(json.dumps(dict(config, **overrides)))
        original = {}
        records = read(WORK / "historical.json")
        for item in records:
            path = Path(item["directory"]) / "matched_starts.pt"
            if digest(path) != item["matched_starts_sha256"]:
                raise ValueError("Historical source starts changed")
            panel = torch.load(path, weights_only=True, map_location="cpu")
            for source in item["source_ids"]:
                if source in original or len(panel[source]) != 3:
                    raise ValueError("Historical starts overlap or are incomplete")
                original[source] = panel[source]
        if set(original) != set(GOALS):
            raise ValueError("Require all historical start identities")
        fresh = {g: [] for g in GOALS}
        scanned = []
        def callback(api, adapter, evaluator):
            for seed in range(51000, 51096):
                found, _, steps = engine.scan_seed(api, adapter, evaluator, reference, fresh, seed, [])
                for source, start in found.items():
                    fresh[source].append(start)
                scanned.append({"seed": seed, "decisions": steps})
                if all(len(group) == 3 for group in fresh.values()):
                    break
        engine.native(WORK, reference, callback)
        with engine.packet(dest) as tmp:
            torch.save({"original": original, "fresh": fresh}, tmp / "starts.pt")
            engine.write(tmp / "receipt.json", dict(binding=binding, files={"starts.pt": digest(tmp / "starts.pt")},
                scan=scanned, fresh_start_counts={s: len(v) for s, v in fresh.items()}))


def block_path(cohort, source, repeat, policy, command):
    return WORK / "packets" / cohort / f"s{source}_r{repeat}" / policy / str(command)


def command_group(cohort, source, repeat, policy, first_command):
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    engine, reference, report, _ = environment()
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable
    sealed = WORK / "starts"
    engine.authenticated_packet(sealed, [digest(WORK / "files.sha256")])
    panel = torch.load(sealed / "starts.pt", weights_only=True, map_location="cpu")[cohort][source]
    binding = [digest(sealed / "receipt.json"), digest(WORK / "policy.npz"), cohort, source, repeat, policy]
    selected = list(range(first_command, first_command + 8))
    paths = {c: block_path(cohort, source, repeat, policy, c) for c in selected}
    with engine.lock(WORK, f"{cohort}_{source}_{repeat}_{policy}_{first_command}"):
        pending = []
        for command, path in paths.items():
            if path.exists():
                engine.authenticated_packet(path, [*binding, command])
            else:
                pending.append(command)
        if not pending:
            return
        with np.load(WORK / "policy.npz") as fit:
            table = fit["one_step_action" if policy == "one_step" else "planned_action"]
        model = ActionTable(table, GoalLayout(**report["layout"]), report["expanded"], report["actions"],
                            blind=policy == "blind").eval()
        def callback(api, adapter, evaluator):
            for command in pending:
                if repeat < len(panel):
                    start = panel[repeat]
                    if start["source"] != source or start["repeat"] != repeat:
                        raise ValueError("Unexpected matched history")
                    before = api["decisions"]()
                    rows = evaluator.execute_trial(api, model, policy="first_hit", start=start, command=command,
                                                   targets=GOALS, horizon=256)
                    steps = api["decisions"]() - before
                    own = next(row for row in rows if row["commanded"])
                    if steps != len(start["prefix"]) + own["elapsed"] or len(rows) != len(GOALS):
                        raise ValueError("Native decision or target accounting differs")
                    engine.gate_state(api, adapter, evaluator, reference)
                else:
                    rows = engine.missing_rows((source, repeat, policy, command), GOALS)
                    steps = 0
                with engine.packet(paths[command]) as tmp:
                    for row in rows:
                        row.update(policy=policy, cohort=cohort)
                        if row.get("trajectory_id"):
                            row["trajectory_id"] = f"{cohort}:{policy}:{row['trajectory_id']}"
                    (tmp / "trials.jsonl").write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
                    engine.write(tmp / "receipt.json", dict(binding=[*binding, command], decisions=steps,
                                                            files={"trials.jsonl": digest(tmp / "trials.jsonl")}))
        if repeat < len(panel):
            engine.native(WORK, reference, callback)
        else:
            callback(None, None, None)


def execute(cohort, source, phase):
    repeats = range(1) if phase == "pilot" else range(3)
    if phase == "pilot" and (cohort != "fresh" or source not in (0, 8)):
        raise ValueError("Pilot only covers the first new histories of DG 0 and DG 8")
    calls = [[sys.executable, __file__, "group", cohort, str(source), str(repeat), policy, str(first)]
             for repeat in repeats for policy in POLICIES for first in (0, 8)]
    def run(command):
        subprocess.run(command, check=True)
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(run, calls))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="stage", required=True)
    actions.add_parser("discover")
    for mode in ("run", "group"):
        part = actions.add_parser(mode)
        part.add_argument("cohort", choices=("fresh", "original"))
        part.add_argument("source", type=int, choices=GOALS)
        if mode == "run":
            part.add_argument("phase", choices=("pilot", "full"))
        else:
            part.add_argument("repeat", type=int, choices=range(3))
            part.add_argument("policy", choices=POLICIES)
            part.add_argument("first", type=int, choices=(0, 8))
    args = parser.parse_args()
    if args.stage == "discover":
        discover()
    elif args.stage == "group":
        command_group(args.cohort, args.source, args.repeat, args.policy, args.first)
    else:
        execute(args.cohort, args.source, args.phase)


if __name__ == "__main__":
    main()

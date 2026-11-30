"""Bind the shorter execution units to the successfully completed native donor."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(here, sources):
    previous = here.parent / "original_source_recovery"
    bundle = json.loads((previous / "bundle.json").read_text())
    receipts = sorted(previous.glob("diagnostic_*.json"))
    observed = json.loads(receipts[-1].read_text())
    states = {line.split("|")[0]: line.split("|")[1:3] for line in observed["accounting"].splitlines()}
    jobs = {int(k): str(v["job"]) for k, v in observed["rows"].items()}
    if states[jobs[12]] != ["COMPLETED", "0:0"] or any(states[jobs[s]] != ["FAILED", "134:0"] for s in sources):
        raise ValueError("Only recover a verified native abort, anchored to completed source 12")
    ref_sha = sha(previous / "source_12/summary.json")
    if ref_sha != observed["rows"]["12"]["files"]["summary.json"]["sha256"]:
        raise ValueError("Local reference does not match remote evidence")
    main_root = Path(bundle["main_root"])
    suffix = "_".join("s" + str(s) for s in sources)
    release = main_root.parent / f"command_recovery_v2_{suffix}"
    cmd = bundle["original_command"]
    native = Path(bundle["source_release"])
    runtime = native.parent / "SF_hipposlam/runtime"
    analysis = json.loads((here.parent / "recovered_full_analysis/environment.json").read_text())["launch"]
    rendered = {}
    required = ["adapter.py", "test_adapter.py", "run_batch.py", "submit.py"]
    plan = dict(schema="intrmotiv/atomic-native-command-recovery/v1", sources=sources, failed_jobs={s: jobs[s] for s in sources},
                reference_job=jobs[12], reference=observed["rows"]["12"]["remote"], reference_sha256=ref_sha,
                original_release_bundle_sha256=sha(previous / "bundle.json"), diagnostic_sha256=sha(receipts[-1]),
                release=str(release), work=str(release / "work"), logs=str(release / "process_logs"),
                outputs={s: str(main_root / f"evaluation_sources_03_recovery2_s{s}") for s in sources},
                native_source=str(native), analysis_source=analysis,
                runtime_paths=[str(runtime / "torch_cuda_2_9_1"), str(runtime / "controller_terminal_binding_v1")],
                run_dir=cmd[cmd.index("--run-dir") + 1], horizon=256, repeats=3, commands=list(range(16)),
                group_size=8, parallel_processes=4, test_file="test_adapter.py",
                local_files={p: sha(here / p) for p in required})
    original = (previous / "recovery_s13.sbatch").read_text()
    # Preserve the trained donor, original evaluator release, assets, caches and
    # model qualification. Only resources and execution boundaries change.
    header = original[original.index("set -euo pipefail"):original.index("# Keep every stage fresh;")]
    for phase in ("discover", "commands"):
        slurm = f"""#!/bin/bash
#SBATCH --job-name=fh_v2_{phase}_{suffix}
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={8 if phase == 'commands' else 2}
#SBATCH --mem={32 if phase == 'commands' else 10}G
#SBATCH --time={'04' if phase == 'commands' else '02'}:00:00
#SBATCH --chdir={release}
#SBATCH --output={release}/slurm/{phase}_%j.out
#SBATCH --error={release}/slurm/{phase}_%j.err
"""
        stage = f"""cd {shlex.quote(str(release))}
sha256sum -c --quiet files.sha256
"$python" run_batch.py {phase} --plan plan.json
sha256sum -c --quiet files.sha256
"""
        path = here / f"{phase}.sbatch"
        path.write_text(slurm + header + stage)
        subprocess.run(["bash", "-n", str(path)], check=True)
        rendered[path.name] = sha(path)
    plan["scripts_sha256"] = rendered
    (here / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    files = [*required, *rendered, "plan.json"]
    (here / "files.sha256").write_text("".join(f"{sha(here / p)}  {p}\n" for p in files))
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", type=int, required=True, choices=(13, 14, 15))
    args = parser.parse_args()
    if args.sources != sorted(set(args.sources)):
        parser.error("Sources must be distinct and sorted")
    print(json.dumps(render(Path(__file__).resolve().parent, args.sources), indent=2))

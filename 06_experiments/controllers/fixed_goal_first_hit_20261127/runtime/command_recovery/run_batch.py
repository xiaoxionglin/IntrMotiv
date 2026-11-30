"""Execute a reviewed, bounded set of native calls and retain each process record."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys


def command_groups(sources):
    return [(source, repeat, policy, tuple(range(first, first + 8))) for source in sources
            for repeat in range(3) for policy in ("source", "first_hit") for first in (0, 8)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("discover", "commands"))
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    job = os.environ["SLURM_JOB_ID"]
    if not job.isdecimal():
        raise ValueError("Expected an allocated compute job")
    release = args.plan.resolve().parent
    if release != Path(plan["release"]):
        raise ValueError("Staged release differs from the reviewed plan")
    work = Path(plan["work"])
    records = Path(plan["logs"]) / job
    records.mkdir(parents=True, exist_ok=False)
    sources = plan["sources"]
    if not sources or not set(sources) <= {13, 14, 15} or len(sources) != len(set(sources)):
        raise ValueError("Unexpected list of failed sources")

    def run(name, argv):
        # Separate scratch and logs across simultaneous children. Files proving
        # individual scientific trials live in the shared durable work directory.
        tmp = Path(os.environ["TMPDIR"]) / name
        tmp.mkdir()
        env = dict(os.environ, TMPDIR=str(tmp), TMP=str(tmp), TEMP=str(tmp),
                   PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1")
        env["PYTHONPATH"] = ":".join((plan["analysis_source"], plan["native_source"], *plan["runtime_paths"]))
        started = datetime.now(timezone.utc).isoformat()
        with (records / (name + ".out")).open("xb") as stdout, (records / (name + ".err")).open("xb") as stderr:
            completed = subprocess.run([sys.executable, *map(str, argv)], cwd=release, env=env,
                                       stdout=stdout, stderr=stderr, check=False)
        receipt = dict(command=list(map(str, argv)), returncode=completed.returncode, started_utc=started,
                       finished_utc=datetime.now(timezone.utc).isoformat())
        (records / (name + ".json")).write_text(json.dumps(receipt, indent=2) + "\n")
        print(name, completed.returncode, flush=True)
        return completed.returncode

    adapter = release / "adapter.py"
    if args.phase == "discover":
        if run("tests", ["-m", "pytest", "-p", "no:cacheprovider", "-q", release / plan["test_file"]]):
            raise RuntimeError("Focused adapter qualification failed")
        prepare = [adapter, "prepare", "--work", work, "--reference", plan["reference"],
                   "--reference-sha256", plan["reference_sha256"], "--run-dir", plan["run_dir"],
                   "--sources", *sources]
        if run("prepare", prepare) or run("discover", [adapter, "discover", "--work", work]):
            raise RuntimeError("Certified start preparation failed")
        return

    def execute(group, attempt):
        source, repeat, policy, commands = group
        name = f"s{source}_r{repeat}_{policy}_c{commands[0]}_{attempt}"
        argv = [adapter, "commands", "--work", work, "--source", source, "--repeat", repeat,
                "--policy", policy, "--commands", *commands]
        return run(name, argv)

    groups = command_groups(sources)
    with ThreadPoolExecutor(max_workers=plan["parallel_processes"]) as pool:
        results = list(pool.map(lambda group: execute(group, "first"), groups))
    # A terminated native process can leave valid earlier commands in its group.
    # The adapter verifies each committed command before filling missing ones.
    # Retry a native abort once, serially with fresh scratch. Other failures need
    # diagnosis and cannot be converted into missing scientific observations.
    for group, result in zip(groups, results):
        if result in (-6, 134):
            result = execute(group, "serial")
        if result:
            raise RuntimeError(f"Command group {group} failed with code {result}")
    for source in sources:
        argv = [adapter, "finalize", "--work", work, "--source", source,
                "--output", plan["outputs"][str(source)]]
        if run(f"finalize_s{source}", argv):
            raise RuntimeError(f"Could not verify complete source {source}")


if __name__ == "__main__":
    main()

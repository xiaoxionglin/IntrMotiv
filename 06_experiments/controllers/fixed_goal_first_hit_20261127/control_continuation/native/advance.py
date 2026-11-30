"""Bind pilot qualification to the already reviewed launcher, and register cohort scoring."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "action_model_native_20261130_r1"
PYTHON = "/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python"
MANIFEST = "178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576"


def put(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Prior evidence differs: {path}")
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def live_dependencies(jobs):
    """Import completed successes by accounting and packets when Slurm has retired their IDs."""
    data = subprocess.check_output(["sacct", "-XnhP", "-j", ",".join(jobs),
                                    "--format=JobIDRaw,State,ExitCode"], text=True)
    states = {row[0]: row[1:3] for line in data.splitlines() if (row := line.split("|"))[0] in jobs}
    names = {p.read_text().strip(): p.name for p in (ROOT / "submitted").glob("*") if p.is_file()}
    pending = []
    for job in jobs:
        if job not in states:
            # A just-submitted job can exist in slurmctld before accounting sees it.
            queued = subprocess.check_output(["squeue", "-h", "-j", job, "-o", "%i"], text=True).split()
            if job not in queued:
                raise ValueError(f"Unverified Slurm job {job}")
            pending.append(job)
            continue
        state, code = states[job]
        if state in ("PENDING", "RUNNING", "CONFIGURING", "COMPLETING"):
            pending.append(job)
            continue
        if (state, code) != ("COMPLETED", "0:0"):
            raise ValueError(f"Unsuccessful dependency {job}: {state}, {code}")
        phase, cohort, source = names[job].split("_")
        starts = hashlib.sha256((ROOT / "starts/receipt.json").read_bytes()).hexdigest()
        table = hashlib.sha256((ROOT / "policy.npz").read_bytes()).hexdigest()
        for r in range(1 if phase == "pilot" else 3):
            for policy in ("one_step", "planned", "blind"):
                for command in range(16):
                    packet = ROOT / "packets" / cohort / f"s{source}_r{r}" / policy / str(command)
                    receipt = json.loads((packet / "receipt.json").read_text())
                    if (receipt["binding"] != [starts, table, cohort, int(source), r, policy, command] or
                            hashlib.sha256((packet / "trials.jsonl").read_bytes()).hexdigest() != receipt["files"]["trials.jsonl"]):
                        raise ValueError(f"Invalid packet for retired successful job {job}: {packet}")
    return pending


def queue(stage, scope, jobs):
    out = HERE / "jobs"
    out.mkdir(exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        name = f"{stage}_{scope}"
        record = out / name
        if record.exists():
            return record.read_text().strip()
        if not jobs or not all(job.isdigit() for job in jobs):
            raise ValueError("Missing dependency job IDs")
        pending = live_dependencies(jobs)
        dependencies = ["--kill-on-invalid-dep=yes", "--dependency=afterok:" + ":".join(pending)] if pending else []
        cmd = ["sbatch", "--parsable", "--partition=cpu", "--cpus-per-task=2", "--mem=10G",
               "--time=01:00:00", *dependencies,
               f"--job-name=gcrl_score_{name}", f"--chdir={HERE}", f"--output={HERE}/slurm/{name}_%j.out",
               f"--error={HERE}/slurm/{name}_%j.err", str(HERE / "after_pilot.sh"), stage, scope]
        put(out / (name + ".json"), json.dumps(cmd, indent=2).encode())
        job = subprocess.check_output(cmd, text=True).strip().split(";")[0]
        if not job.isdigit():
            raise ValueError("Unrecognized Slurm receipt")
        put(record, (job + "\n").encode())
        return job


def check_inputs():
    if hashlib.sha256((ROOT / "files.sha256").read_bytes()).hexdigest() != MANIFEST:
        raise ValueError("Native release is not the reviewed one")
    subprocess.run(["sha256sum", "-c", "--quiet", "files.sha256"], check=True, cwd=ROOT)
    subprocess.run(["sha256sum", "-c", "--quiet", "files.sha256"], check=True, cwd=HERE)


def run(phase, cohort):
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Analysis runs in the allocated Slurm job")
    check_inputs()
    result = subprocess.check_output([PYTHON, str(HERE / "metrics_v2.py"), str(ROOT), phase, cohort])
    report = json.loads(result)
    if report["phase"] != phase or report["cohort"] != cohort:
        raise ValueError("Unexpected scientific analysis")
    put(HERE / f"{phase}_{cohort}.json", result)
    if phase == "pilot":
        put(ROOT / "pilot_gate.json", result)
        if not report["expand"]:
            return
        if not report["qualified"]:
            raise ValueError("Positive score without complete pilot qualification")
        review = json.loads((HERE / "full_review.json").read_text())
        before = subprocess.check_output([PYTHON, str(ROOT / "submit.py"), "full"])
        if json.loads(before) != review or len(review) != 32:
            raise ValueError("Full job commands differ from the pre-pilot review")
        submitted = subprocess.check_output([PYTHON, str(ROOT / "submit.py"), "full", "--submit"])
        put(HERE / "full_submission.json", submitted)
        for group in ("fresh", "original"):
            jobs = [r["job"] for r in json.loads(submitted) if r["stage"].startswith("full_" + group + "_")]
            if len(jobs) != 16:
                raise ValueError("Incomplete source panel in submitted plan")
            queue("full", group, jobs)


if __name__ == "__main__":
    phase, scope = sys.argv[1:]
    if phase == "queue":
        check_inputs()
        print(queue("pilot", "fresh", [(ROOT / "submitted" / f"pilot_fresh_{s}").read_text().strip() for s in (0, 8)]))
    else:
        run(phase, scope)

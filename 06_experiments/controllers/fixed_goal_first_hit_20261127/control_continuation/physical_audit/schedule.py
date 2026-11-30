"""Register physical postprocessing once per phase, preserving the native pilot decision."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "action_model_native_20261130_r1"
SCORER = HERE.parent / "action_model_score_20261130_v2"
ACTIVE_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING"}
GOALS = range(16)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def lookup_live(entries):
    """Already successful jobs are certified by their output receipts in addition to accounting."""
    if not entries or not all(job.isdigit() for job in entries):
        raise ValueError("Invalid Slurm input job IDs")
    rows = subprocess.check_output(
        ["sacct", "-XnhP", "-j", ",".join(entries), "--format=JobIDRaw,State,ExitCode"],
        text=True,
    )
    by_id = {
        fields[0]: fields[1:3]
        for row in rows.splitlines()
        if (fields := row.split("|"))[0] in entries
    }
    live = []
    for job, verify_complete in entries.items():
        if job not in by_id:
            current = subprocess.check_output(
                ["squeue", "-h", "-j", job, "-o", "%i"], text=True
            ).split()
            if job not in current:
                raise ValueError(f"Slurm did not identify job {job}")
            live.append(job)
        elif by_id[job][0] in ACTIVE_STATES:
            live.append(job)
        elif by_id[job] == ["COMPLETED", "0:0"]:
            verify_complete()
        else:
            raise ValueError(f"Cannot use dependency {job}: {by_id[job]}")
    return live


def verify_rollout(cohort, src, pilot):
    start_hash = digest(NATIVE / "starts/receipt.json")
    fit_hash = digest(NATIVE / "policy.npz")
    for repeat in range(1 if pilot else 3):
        for policy in ("one_step", "planned", "blind"):
            for command in GOALS:
                path = (
                    NATIVE
                    / "packets"
                    / cohort
                    / f"s{src}_r{repeat}"
                    / policy
                    / str(command)
                )
                record = json.loads((path / "receipt.json").read_text())
                if record["binding"] != [
                    start_hash,
                    fit_hash,
                    cohort,
                    src,
                    repeat,
                    policy,
                    command,
                ] or record["files"] != {"trials.jsonl": digest(path / "trials.jsonl")}:
                    raise ValueError(f"Invalid completed packet: {path}")


def gate():
    path = SCORER / "pilot_fresh.json"
    report = json.loads(path.read_text())
    if (
        path.read_bytes() != (NATIVE / "pilot_gate.json").read_bytes()
        or report["table_sha256"] != digest(NATIVE / "policy.npz")
        or report["starts_receipt_sha256"] != digest(NATIVE / "starts/receipt.json")
        or report["cohort"] != "fresh"
        or report["phase"] != "pilot"
    ):
        raise ValueError("Native gate receipt disagrees with frozen pilot artifacts")
    return report


def jobs(cohort, sources, pilot):
    phase = "pilot" if pilot else "full"
    ids = {
        (NATIVE / "submitted" / f"{phase}_{cohort}_{src}").read_text().strip(): (
            lambda src=src: verify_rollout(cohort, src, pilot)
        )
        for src in sources
    }
    if len(ids) != len(sources):
        raise ValueError("Duplicated source-job ID")
    return ids


def submit(tag, input_jobs, application, submit_jobs):
    base = [
        "sbatch",
        "--parsable",
        "--partition=cpu",
        "--ntasks=1",
        "--cpus-per-task=2",
        "--mem=8G",
        "--time=00:45:00",
        f"--chdir={HERE}",
        f"--job-name=dgpa_{tag}",
        f"--output={HERE}/slurm/{tag}_%j.out",
        f"--error={HERE}/slurm/{tag}_%j.err",
    ]
    submitted = HERE / "submitted"
    file = submitted / f"{tag}.json"
    if file.exists():
        record = json.loads(file.read_text())
        if record["application"] != application or record["inputs"] != sorted(
            input_jobs
        ):
            raise ValueError("Existing registration differs from requested input jobs")
        return record
    live = lookup_live(input_jobs)
    deps = (
        ["--kill-on-invalid-dep=yes", "--dependency=afterok:" + ":".join(live)]
        if live
        else []
    )
    command = base + deps + application
    record = dict(
        stage=tag, command=command, inputs=sorted(input_jobs), application=application
    )
    if submit_jobs:
        jid = subprocess.check_output(command, text=True).strip().split(";")[0]
        if not jid.isdigit():
            raise ValueError("Unrecognized physical scoring job")
        record["job_id"] = jid
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2) + "\n")
        os.replace(tmp, file)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "expand"))
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    subprocess.run(["sha256sum", "--quiet", "-c", "files.sha256"], cwd=HERE, check=True)
    expected = json.loads((HERE / "inputs.json").read_text())
    if (
        digest(NATIVE / "files.sha256") != expected["native_manifest_sha256"]
        or digest(SCORER / "files.sha256") != expected["score_manifest_sha256"]
    ):
        raise ValueError("Native or gate release differs from reviewed deployment")
    if args.submit:
        (HERE / "submitted").mkdir(exist_ok=True)
        (HERE / "slurm").mkdir(exist_ok=True)
    # Serialize schedule operations across manual review, submission and asynchronous expansion.
    with (HERE / ".schedule.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if args.stage == "pilot":
            origins = jobs("fresh", (0, 8), True)
            if sorted(origins) != sorted(expected["afterok"]):
                raise ValueError("Original pilot dependencies changed")
            result = [
                submit(
                    "pilot_fresh",
                    origins,
                    [str(HERE / "run_nemo.sh"), "fresh", "pilot", str(NATIVE)],
                    args.submit,
                ),
                submit(
                    "dispatch_full",
                    {expected["submitted_job_id"]: gate},
                    [str(HERE / "after_gate.sh")],
                    args.submit,
                ),
            ]
        else:
            if not os.environ.get("SLURM_JOB_ID"):
                raise ValueError("Dispatch only from a Slurm allocation")
            decision = gate()
            if decision["expand"]:
                if not decision["qualified"]:
                    raise ValueError("Unqualified expansion")
                rows = json.loads((SCORER / "full_submission.json").read_text())
                actual = {r["stage"]: r["job"] for r in rows}
                expected_ids = {
                    f"full_{cohort}_{src}": (
                        NATIVE / "submitted" / f"full_{cohort}_{src}"
                    )
                    .read_text()
                    .strip()
                    for cohort in ("fresh", "original")
                    for src in GOALS
                }
                if (
                    len(rows) != 32
                    or len(set(expected_ids.values())) != 32
                    or actual != expected_ids
                ):
                    raise ValueError("Official full rollout submission is not complete")
                result = [
                    submit(
                        f"full_{cohort}",
                        jobs(cohort, GOALS, False),
                        [str(HERE / "run_nemo.sh"), cohort, "full", str(NATIVE)],
                        args.submit,
                    )
                    for cohort in ("fresh", "original")
                ]
            else:
                result = [
                    dict(
                        phase="full",
                        status="not_expanded",
                        pilot_gate_sha256=digest(SCORER / "pilot_fresh.json"),
                    )
                ]
            if args.submit:
                (HERE / "expansion_decision.json").write_text(
                    json.dumps(result, indent=2) + "\n"
                )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

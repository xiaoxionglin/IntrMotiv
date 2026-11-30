"""Review the two ordinary Slurm jobs or submit the verified release once."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    plan = json.loads((here / "plan.json").read_text())
    workspace = Path("/work/classic/fr_xl1014-corridor-geometry")
    if (here != Path(plan["release"]) or workspace not in here.parents or
            not all(workspace in Path(p).resolve().parents for p in
                    (plan["work"], plan["logs"], plan["reference"], *plan["outputs"].values()))):
        raise ValueError("Review requires the intended allocated workspace")
    subprocess.run(["sha256sum", "-c", "--quiet", "files.sha256"], cwd=here, check=True)
    ref = Path(plan["reference"]) / "summary.json"
    if hashlib.sha256(ref.read_bytes()).hexdigest() != plan["reference_sha256"]:
        raise ValueError("Certified source 12 changed")
    if any(Path(output).exists() for output in plan["outputs"].values()) or Path(plan["work"]).exists():
        raise ValueError("A recovery output already exists. Inspect existing evidence before submitting.")
    ids = [plan["reference_job"], *plan["failed_jobs"].values()]
    accounting = subprocess.check_output(["sacct", "-X", "-n", "-P", "-j", ",".join(ids),
                                          "-o", "JobID,State,ExitCode,Elapsed"], text=True)
    statuses = {row.split("|")[0]: row.split("|")[1:3] for row in accounting.splitlines()}
    if (statuses[plan["reference_job"]] != ["COMPLETED", "0:0"] or
            any(statuses[j] != ["FAILED", "134:0"] for j in plan["failed_jobs"].values())):
        raise ValueError("Recovery job state differs from the recorded aborts")
    estimate = shutil.disk_usage(here).free
    if estimate < 2 * (1 << 30):
        raise ValueError("Insufficient space for bounded evaluation traces")
    review = dict(schema="intrmotiv/command-recovery-launch/v1", plan_sha256=hashlib.sha256(
        (here / "plan.json").read_bytes()).hexdigest(), accounting=accounting, free_bytes=estimate,
        phases=["discover", "commands"], dependency="commands after successful discovery",
        qualified_check="Focused adapter tests run on the compute node before discovery",
        data=plan["work"], outputs=plan["outputs"], jobs=[])
    if not args.submit:
        print(json.dumps(review, indent=2))
        return
    receipt = here / "submission.json"
    with receipt.open("x") as stream:
        json.dump(review, stream, indent=2)
    for phase in review["phases"]:
        cmd = ["sbatch", "--parsable"]
        if phase == "commands":
            cmd.append("--dependency=afterok:" + review["jobs"][0]["job_id"])
        cmd.append(str(here / f"{phase}.sbatch"))
        proc = subprocess.run(cmd, text=True, capture_output=True)
        record = dict(phase=phase, command=cmd, returncode=proc.returncode, stdout=proc.stdout,
                      stderr=proc.stderr, utc=datetime.now(timezone.utc).isoformat())
        review["jobs"].append(record)
        job = proc.stdout.strip().split(";", 1)[0]
        if proc.returncode == 0 and job.isdecimal():
            record["job_id"] = job
        receipt.write_text(json.dumps(review, indent=2) + "\n")
        proc.check_returncode()
        if "job_id" not in record:
            raise ValueError("Unrecognized Slurm receipt")
    print(json.dumps(review, indent=2))


if __name__ == "__main__":
    main()

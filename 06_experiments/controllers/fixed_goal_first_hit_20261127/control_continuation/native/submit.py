"""Print or submit ordinary pilot/expansion jobs and persist each returned job ID."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pilot", "full"))
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    pilot = args.phase == "pilot"
    items = ([("discover", ["discover"])] if pilot else [])
    cohorts = ("fresh",) if pilot else ("fresh", "original")
    sources = (0, 8) if pilot else range(16)
    for cohort in cohorts:
        for source in sources:
            items.append((f"{args.phase}_{cohort}_{source}", ["run", cohort, str(source), args.phase]))
    submitted = ROOT / "submitted"
    if args.submit:
        submitted.mkdir(exist_ok=True)
        if not pilot and not (ROOT / "pilot_gate.json").is_file():
            raise ValueError("Review the completed pilot and freeze its signed expansion decision")
        if not pilot and not json.loads((ROOT / "pilot_gate.json").read_text())["expand"]:
            raise ValueError("Pilot decision did not select expansion")
    rows = []
    for name, argv in items:
        command = ["sbatch", "--parsable", "--partition=cpu", "--ntasks=1", "--cpus-per-task=8",
                   "--mem=32G", "--time=04:00:00", f"--chdir={ROOT}", "--job-name=gcrl_" + name,
                   f"--output={ROOT}/slurm/{name}_%j.out", f"--error={ROOT}/slurm/{name}_%j.err"]
        if pilot and name != "discover":
            dep = (submitted / "discover").read_text().strip() if args.submit else "<discovery-job>"
            command += ["--dependency=afterok:" + dep, "--kill-on-invalid-dep=yes"]
        command += [str(ROOT / "run.sh"), *argv]
        rec = {"stage": name, "command": command}
        if args.submit:
            with (submitted / ".lock").open("a") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                receipt = submitted / name
                if not receipt.exists():
                    job = subprocess.check_output(command, text=True).strip().split(";")[0]
                    if not job.isdigit():
                        raise ValueError("Invalid sbatch receipt")
                    receipt.write_text(job + "\n")
                rec["job"] = receipt.read_text().strip()
        rows.append(rec)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

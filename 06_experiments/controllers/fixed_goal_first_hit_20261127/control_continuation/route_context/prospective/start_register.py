"""Register a single acquisition job per physical reset, with the first seed as preflight."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess


SEEDS = range(72500, 72516)
HERE = Path(__file__).resolve().parent


def submit_once(receipt, command):
    """Submit one immutable command under a receipt-specific lock and return its job ID."""
    with receipt.with_suffix(".lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if not receipt.exists():
            job = subprocess.check_output(command, text=True).strip().split(";")[0]
            if not job.isdigit():
                raise ValueError(f"Unexpected Slurm job ID: {job!r}")
            writing = receipt.with_suffix(".tmp")
            writing.write_text(json.dumps(dict(command=command, job=job)) + "\n")
            writing.replace(receipt)
        saved = json.loads(receipt.read_bytes())
        if saved["command"] != command or not saved["job"].isdigit():
            raise ValueError(f"Existing registration differs at {receipt}")
        return saved["job"]


def register(root, live):
    root = Path(root)
    receipts = root / "start_jobs"
    if live:
        receipts.mkdir(exist_ok=True)
        (root / "slurm").mkdir(exist_ok=True)
    pilot = "RESET_PREFLIGHT"
    for seed in SEEDS:
        cmd = ["sbatch", "--parsable", "--partition=cpu", "--constraint=milan", "--exclude=n3507",
               "--ntasks=1", "--cpus-per-task=2", "--mem=12G", "--time=00:30:00", f"--chdir={root}",
               f"--output={root}/slurm/%j.out", f"--error={root}/slurm/%j.err",
               f"--job-name=dg_acquire_{seed}"]
        if seed != SEEDS.start:
            cmd.extend([f"--dependency=afterok:{pilot}", "--kill-on-invalid-dep=yes"])
        cmd.extend([str(root / "start.sh"), str(seed)])
        if not live:
            print(json.dumps(cmd))
            continue
        job = submit_once(receipts / f"{seed}.json", cmd)
        if seed == SEEDS.start:
            pilot = job
        print(seed, job, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    register(HERE, parser.parse_args().submit)

"""Submit only paths which were still searching when the controllers diverge."""
import argparse
import gzip
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent


def shards():
    data = json.loads(gzip.decompress((HERE / "baseline.json.gz").read_bytes()))
    by_pair = {(x["policy"], x["block"], x["command"]): x for x in data["records"]}
    if len(by_pair) != len(data["records"]) or len(by_pair) != 512:
        raise ValueError("Incomplete baseline panel")
    jobs = []
    for mode in ("aware", "blind"):
        for block in range(16, 32):
            goals = []
            for g in range(16):
                row = by_pair[f"directed_{mode}", block, g]
                if not row["issued"] or row["censored"]:
                    raise ValueError("Unresolved baseline command")
                if row["elapsed"] > 128:
                    goals.append(g)
            jobs.extend((mode, block, goals[i:i+2]) for i in range(0,len(goals),2))
    return jobs


def submit(live, *, jobs=None, root=HERE, job_prefix="dg_return"):
    if jobs is None:
        jobs=shards()
    dependency = "PREFLIGHT"
    for j,(mode, block, goals) in enumerate(jobs):
        command = ["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507",
                   "--ntasks=1","--cpus-per-task=2","--mem=12G","--time=00:30:00",
                   f"--chdir={root}",f"--output={root}/slurm/%j.out",f"--error={root}/slurm/%j.err",
                   f"--job-name={job_prefix}_{j}"]
        if j:
            command.extend([f"--dependency=afterok:{dependency}", "--kill-on-invalid-dep=yes"])
        command.extend([str(root/"run.sh"),mode,str(block), *map(str,goals)])
        if not live:
            print(json.dumps(command))
            continue
        path = root/"jobs"/f"{j}.json"
        if not path.exists():
            job = subprocess.check_output(command,text=True).strip().split(";")[0]
            if not job.isdigit():
                raise ValueError("Bad scheduler receipt")
            path.write_text(json.dumps(dict(command=command,job=job)))
        rec = json.loads(path.read_bytes())
        if rec["command"] != command:
            raise ValueError("Registration changed")
        if j == 0:
            dependency = rec["job"]
        print(rec["job"],flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    submit(p.parse_args().submit)

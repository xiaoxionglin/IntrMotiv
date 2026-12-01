"""Review and submit one ordinary native job per development reset."""
import argparse
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
BLOCKS = (0,5,10,15)


def register(live):
    dependency = "PREFLIGHT"
    for b in BLOCKS:
        command = ["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507",
                   "--ntasks=1","--cpus-per-task=2","--mem=12G","--time=02:00:00",
                   f"--job-name=dg_retry_{b}",f"--chdir={HERE}",f"--output={HERE}/slurm/%j.out",
                   f"--error={HERE}/slurm/%j.err"]
        if b:
            command += [f"--dependency=afterok:{dependency}","--kill-on-invalid-dep=yes"]
        command += [str(HERE/"run.sh"),str(b)]
        receipt = HERE / f"job_{b}.json"
        if live:
            if not receipt.exists():
                job=subprocess.check_output(command,text=True).strip().split(";")[0]
                if not job.isdigit(): raise RuntimeError("Unexpected scheduler response")
                receipt.write_text(json.dumps(dict(job=job,command=command)))
            rec=json.loads(receipt.read_text())
            if rec["command"] != command: raise ValueError("Mismatched registration")
            if b==0: dependency=rec["job"]
            print(rec["job"])
        else:
            print(json.dumps(command))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--submit",action="store_true")
    register(parser.parse_args().submit)

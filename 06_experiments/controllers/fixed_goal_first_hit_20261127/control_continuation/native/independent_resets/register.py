"""Register the predeclared independent jobs with a technical afterok dependency only."""
import argparse
from pathlib import Path
import json
import subprocess

HERE=Path(__file__).resolve().parent
def run(submit):
    ids=[]
    for block in range(64):
        command=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507","--ntasks=1",
                 "--cpus-per-task=8","--mem=32G","--time=03:00:00","--job-name=dg_independent_"+str(block),
                 "--chdir="+str(HERE),"--output="+str(HERE/"slurm/%j.out"),"--error="+str(HERE/"slurm/%j.err")]
        if block:
            command+=["--dependency=afterok:"+ids[0],"--kill-on-invalid-dep=yes"]
        command += [str(HERE/"run.sh"),str(block)]
        if submit:
            receipt=HERE/"jobs"/f"{block}.json"
            if not receipt.exists():
                job=subprocess.check_output(command,text=True).strip().split(";")[0]
                if not job.isdigit():raise ValueError("Invalid Slurm ID")
                receipt.write_text(json.dumps(dict(job=job,command=command)))
            ids.append(json.loads(receipt.read_text())["job"])
        else:
            ids.append("<preflight>")
            print(json.dumps(command))
    if submit: print(json.dumps(ids))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    run(p.parse_args().submit)

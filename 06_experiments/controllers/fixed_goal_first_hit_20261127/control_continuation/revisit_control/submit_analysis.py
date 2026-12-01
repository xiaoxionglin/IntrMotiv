"""Submit one lightweight field and trajectory verification after its live native jobs."""
import argparse
import json
from pathlib import Path
import subprocess
from collect import NAMES

HERE=Path(__file__).resolve().parent
def run(group,live):
    folder=HERE.parent/NAMES[group]
    files=folder.glob("job_*.json") if group=="retry" else (folder/"jobs").glob("*.json")
    ids=[json.loads(f.read_text())["job"] for f in files]
    if not ids:raise ValueError("No native receipts")
    completed=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(ids),"-o","JobIDRaw,State"],text=True)
    state=dict(line.split("|")[:2] for line in completed.splitlines())
    if set(state)!=set(ids) or set(state.values())-{"PENDING","RUNNING","COMPLETED","COMPLETING"}:
        raise ValueError(f"Incomplete or failed native execution: {set(state.values())} / {len(state)}")
    active=[j for j in ids if state[j]!="COMPLETED"]
    cmd=["sbatch","--parsable","--partition=cpu","--cpus-per-task=1","--mem=4G","--time=00:20:00",
         f"--chdir={HERE}",f"--output={HERE}/slurm/%j.out",f"--error={HERE}/slurm/%j.err",f"--job-name=dg_check_{group}"]
    if active:cmd+=["--dependency=afterok:"+":".join(active),"--kill-on-invalid-dep=yes"]
    cmd += [str(HERE/"physical.sh"),group]
    if live:
        receipt=HERE/f"analysis_{group}.json"
        if not receipt.exists():
            job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
            if not job.isdigit():raise ValueError("Unexpected job ID")
            receipt.write_text(json.dumps(dict(job=job,command=cmd)))
        print(receipt.read_text())
    else:print(json.dumps(cmd))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=list(NAMES))
    p.add_argument("--submit",action="store_true")
    args=p.parse_args()
    run(args.group,args.submit)

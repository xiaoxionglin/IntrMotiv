"""Review or register ordinary CPU jobs following one technical preflight."""
import argparse
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent


def submit(live,preflight_only=False):
    groups=[[0]]+[[i,i+60] if i<60 else [i] for i in range(1,61)]
    if sorted(b for group in groups for b in group)!=list(range(120)):
        raise ValueError("Invalid block assignment")
    receipts=HERE/"jobs"
    if live:
        receipts.mkdir(exist_ok=True)
        (HERE/"slurm").mkdir(exist_ok=True)
    ids=[]
    for group in groups[:1] if preflight_only else groups:
        cmd=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507","--ntasks=1",
             "--cpus-per-task=2","--mem=12G","--time=02:00:00","--job-name=dg4_"+str(group[0]),
             "--chdir="+str(HERE),"--output="+str(HERE/"slurm/%j.out"),"--error="+str(HERE/"slurm/%j.err")]
        if ids:
            cmd+=["--dependency=afterok:"+ids[0],"--kill-on-invalid-dep=yes"]
        cmd += [str(HERE/"run.sh"),*map(str,group)]
        if live:
            rec=receipts/f"{group[0]}.json"
            if not rec.exists():
                job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
                if not job.isdigit(): raise ValueError("Unexpected job ID")
                rec.write_text(json.dumps(dict(job=job,command=cmd)))
            ids.append(json.loads(rec.read_text())["job"])
        else:
            ids.append("PREFLIGHT")
            print(json.dumps(cmd))
    if live: print(json.dumps(ids))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    p.add_argument("--preflight-only",action="store_true")
    args=p.parse_args()
    submit(args.submit,args.preflight_only)

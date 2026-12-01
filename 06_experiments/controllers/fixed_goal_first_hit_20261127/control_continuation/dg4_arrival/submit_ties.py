"""Register supplementary ablations only after the relevant native blocks exist."""
import argparse
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent


def submit(live):
    parents={}
    for path in (HERE/"jobs").glob("*.json"):
        receipt=json.loads(path.read_text())
        cmd=receipt["command"]
        for b in cmd[cmd.index(str(HERE/"run.sh"))+1:]:
            parents[int(b)]=receipt["job"]
    if set(parents)!=set(range(120)):
        raise ValueError("Incomplete original job registry")
    groups=[[0]]+[list(range(i,120,30)) for i in range(1,31)]
    if sorted(x for g in groups for x in g)!=list(range(120)):raise ValueError("Overlapping blocks")
    first=None
    for blocks in groups:
        deps={parents[b] for b in blocks}
        if first:deps.add(first)
        cmd=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507","--ntasks=1",
             "--cpus-per-task=2","--mem=12G","--time=01:00:00","--job-name=dg4_tie_"+str(blocks[0]),
             "--chdir="+str(HERE),"--output="+str(HERE/"slurm/%j.out"),"--error="+str(HERE/"slurm/%j.err"),
             "--kill-on-invalid-dep=yes","--dependency=afterok:"+":".join(sorted(deps)),str(HERE/"tie_run.sh"),*map(str,blocks)]
        if live:
            rec=HERE/"tie_jobs"/f"{blocks[0]}.json"
            rec.parent.mkdir(exist_ok=True)
            if not rec.exists():
                job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
                if not job.isdigit():raise ValueError("Invalid job ID")
                rec.write_text(json.dumps(dict(job=job,command=cmd)))
            job=json.loads(rec.read_text())["job"]
            print(job,flush=True)
        else:
            print(json.dumps(cmd))
            job="PREFLIGHT"
        if first is None:first=job


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    submit(p.parse_args().submit)

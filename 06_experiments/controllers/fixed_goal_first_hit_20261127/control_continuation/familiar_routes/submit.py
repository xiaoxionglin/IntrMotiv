"""Review and submit goal-blind calibration and its frozen-library evaluation."""
import argparse
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
def submit(live):
    jobs=[("collect",b,[t]) for b in (0,5) for t in range(8)]
    jobs += [("eval",b,list(range(i,i+4))) for b in (0,5,10,15) for i in range(0,16,4)]
    receipts=[]
    for j,(mode,b,items) in enumerate(jobs):
        cmd=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507","--ntasks=1",
             "--cpus-per-task=2","--mem=12G","--time=01:00:00",f"--chdir={HERE}",f"--output={HERE}/slurm/%j.out",
             f"--error={HERE}/slurm/%j.err",f"--job-name=dg_tape_{j}"]
        dependencies=[] if j==0 else receipts[:1] if mode=="collect" else receipts[:16]
        if dependencies:cmd += ["--dependency=afterok:"+":".join(dependencies),"--kill-on-invalid-dep=yes"]
        cmd += [str(HERE/"run.sh"),mode,str(b),*map(str,items)]
        if live:
            p=HERE/"jobs"/f"{j}.json"
            if not p.exists():
                job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
                if not job.isdigit():raise ValueError("Invalid job ID")
                p.write_text(json.dumps(dict(job=job,command=cmd)))
            rec=json.loads(p.read_text())
            if rec["command"]!=cmd:raise ValueError("Receipt differs from planned command")
            receipts.append(rec["job"])
            print(rec["job"])
        else:
            print(json.dumps(cmd))
            receipts.append(f"REVIEW{j}")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    submit(p.parse_args().submit)

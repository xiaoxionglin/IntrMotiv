"""Submit disjoint ordinary jobs after a single real-command preflight."""
import argparse
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent
def submit(live):
    pilot=(0,"route",[4])
    jobs=[pilot]
    for b in (0,5,10,15):
        for kind in ("route","filter"):
            goals=[g for g in range(16) if (b,kind,[g])!=pilot]
            jobs.extend((b,kind,goals[i:i+4]) for i in range(0,len(goals),4))
    assert len({(b,k,g) for b,k,gs in jobs for g in gs})==sum(len(gs) for b,k,gs in jobs)==128
    dependency="PREFLIGHT"
    for j,(b,k,gs) in enumerate(jobs):
        cmd=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507","--ntasks=1",
             "--cpus-per-task=2","--mem=12G","--time=01:00:00",f"--chdir={HERE}",f"--output={HERE}/slurm/%j.out",
             f"--error={HERE}/slurm/%j.err",f"--job-name=dg_fb_{j}"]
        if j:cmd += [f"--dependency=afterok:{dependency}","--kill-on-invalid-dep=yes"]
        cmd += [str(HERE/"run.sh"),str(b),k,*map(str,gs)]
        if live:
            p=HERE/"jobs"/f"{j}.json"
            if not p.exists():
                job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
                if not job.isdigit():raise ValueError("Invalid Slurm response")
                p.write_text(json.dumps(dict(job=job,command=cmd)))
            rec=json.loads(p.read_text())
            if rec["command"]!=cmd:raise ValueError("Duplicate registration with different command")
            if j==0:dependency=rec["job"]
            print(rec["job"])
        else:print(json.dumps(cmd))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    submit(p.parse_args().submit)

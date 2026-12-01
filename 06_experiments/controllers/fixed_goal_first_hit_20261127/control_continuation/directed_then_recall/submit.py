"""One preflight and 64 disjoint ordinary jobs for reserved-source command blocks."""
import argparse
import json
from pathlib import Path
import subprocess
HERE=Path(__file__).resolve().parent

def run(live):
    pilot=(16,[4])
    jobs=[pilot]
    for b in range(16,32):
        cmds=[g for g in range(16) if (b,[g])!=pilot]
        jobs.extend((b,cmds[i:i+4]) for i in range(0,len(cmds),4))
    assert len({(b,g) for b,gs in jobs for g in gs})==sum(len(gs) for b,gs in jobs)==256
    dependency="PREFLIGHT"
    for j,(b,gs) in enumerate(jobs):
        cmd=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507","--ntasks=1",
             "--cpus-per-task=2","--mem=12G","--time=01:00:00",f"--chdir={HERE}",f"--output={HERE}/slurm/%j.out",
             f"--error={HERE}/slurm/%j.err",f"--job-name=dg_direct_{j}"]
        if j:cmd += [f"--dependency=afterok:{dependency}","--kill-on-invalid-dep=yes"]
        cmd += [str(HERE/"run.sh"),str(b),*map(str,gs)]
        if live:
            p=HERE/"jobs"/f"{j}.json"
            if not p.exists():
                job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
                if not job.isdigit():raise ValueError("Invalid job ID")
                p.write_text(json.dumps(dict(job=job,command=cmd)))
            rec=json.loads(p.read_text())
            if rec["command"]!=cmd:raise ValueError("Changed registration")
            if j==0:dependency=rec["job"]
            print(rec["job"])
        else:print(json.dumps(cmd))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    run(p.parse_args().submit)

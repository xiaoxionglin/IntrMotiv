"""Register nonoverlapping exploration and matched queries with native preflights."""
import argparse
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent

def run(live):
    jobs=[]
    def register(args,deps):
        cmd=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507",
             "--ntasks=1","--cpus-per-task=2","--mem=12G","--time=01:00:00",f"--chdir={HERE}",
             f"--output={HERE}/slurm/%j.out",f"--error={HERE}/slurm/%j.err",f"--job-name=dg_shift_{len(jobs)}"]
        if deps:cmd += ["--dependency=afterok:"+":".join(deps),"--kill-on-invalid-dep=yes"]
        cmd += [str(HERE/"run.sh"),*map(str,args)]
        if live:
            file=HERE/"jobs"/f"{len(jobs)}.json"
            if not file.exists():
                job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
                if not job.isdigit():raise ValueError("Invalid job registration")
                file.write_text(json.dumps(dict(job=job,command=cmd)))
            rec=json.loads(file.read_text())
            if rec["command"]!=cmd:raise ValueError("Changed registration")
            key=rec["job"]
            print(key,flush=True)
        else:
            print(json.dumps(cmd))
            key=f"REVIEW{len(jobs)}"
        jobs.append(key)
        return key
    pilot=("history",34,3,4)
    preflight=register(pilot,[])
    issued={pilot}
    for b in (34,42):
        for a in (3,4):
            for mode in ("history","sensory"):
                goals=[g for g in range(16) if (mode,b,a,g) not in issued]
                for i in range(0,len(goals),4):
                    part=goals[i:i+4]
                    register((mode,b,a,*part),[preflight])
                    issued.update((mode,b,a,g) for g in part)
    if len(issued)!=128:raise ValueError("Incomplete panel")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    run(p.parse_args().submit)

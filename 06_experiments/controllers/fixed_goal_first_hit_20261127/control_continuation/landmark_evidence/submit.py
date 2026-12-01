"""Print or register two disjoint calibration tapes per ordinary native job."""
import argparse,json,subprocess
from pathlib import Path
HERE=Path(__file__).resolve().parent
def run(live):
    dependency="PREFLIGHT"
    for b in range(32,48):
        for t in (0,2):
            cmd=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507","--ntasks=1",
                 "--cpus-per-task=2","--mem=12G","--time=01:00:00",f"--chdir={HERE}",f"--output={HERE}/slurm/%j.out",
                 f"--error={HERE}/slurm/%j.err",f"--job-name=dg_evidence_{b}_{t}"]
            if (b,t)!=(32,0):cmd += [f"--dependency=afterok:{dependency}","--kill-on-invalid-dep=yes"]
            cmd += [str(HERE/"run.sh"),str(b),str(t),str(t+1)]
            if live:
                p=HERE/"jobs"/f"{b}_{t}.json"
                if not p.exists():
                    job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
                    if not job.isdigit():raise ValueError("Invalid job ID")
                    p.write_text(json.dumps(dict(job=job,command=cmd)))
                rec=json.loads(p.read_text())
                if rec["command"]!=cmd:raise ValueError("Changed registration")
                if (b,t)==(32,0):dependency=rec["job"]
                print(rec["job"])
            else:print(json.dumps(cmd))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--submit",action="store_true")
    run(p.parse_args().submit)

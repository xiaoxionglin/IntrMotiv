"""Review and schedule diagnostic DG4 replays on the sixty original noninitial starts."""
import json,subprocess,sys
from pathlib import Path
here=Path(__file__).resolve().parent
blocks=[b for b in range(64) if b%16!=4]
for i in range(30):
    cmd=["sbatch","--parsable","--partition=cpu","--constraint=milan","--exclude=n3507","--cpus-per-task=2","--mem=12G",
         "--time=01:00:00","--job-name=dg4_revisit_"+str(i),"--chdir="+str(here),
         "--output="+str(here/"slurm/%j.out"),"--error="+str(here/"slurm/%j.err"),
         str(here/"revisit_run.sh"),str(blocks[i]),str(blocks[i+30])]
    if sys.argv[1:]==["--submit"]:
        path=here/"revisit_jobs"/f"{i}.json"
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
            if not job.isdigit():raise ValueError("Invalid job ID")
            path.write_text(json.dumps(dict(command=cmd,job=job)))
        print(json.loads(path.read_text())["job"])
    else:print(json.dumps(cmd))

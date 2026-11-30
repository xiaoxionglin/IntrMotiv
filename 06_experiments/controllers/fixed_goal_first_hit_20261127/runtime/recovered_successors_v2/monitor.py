"""Monitor the submitted successors and publish portable results when each stage completes."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from transfer import SSH, HERE

RUNTIME = HERE.parent
OLD = RUNTIME/"recovered_full_analysis"
CROSS = RUNTIME.parent/"multifield_command/physical_crossings"
LIVE={"PENDING","RUNNING","CONFIGURING","COMPLETING","SUSPENDED","RESIZING","REQUEUED"}


def run(script, *args):
    subprocess.run([sys.executable, str(script), *map(str,args)], check=True)


def local_followups(stage, rendered):
    path=RUNTIME/"full_local_followups"/stage/"completion.json"
    if not path.exists():
        run(OLD/"complete_local.py",stage,"--launch-dir",rendered)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checks",type=int,default=100)
    p.add_argument("--seconds",type=int,default=180)
    args=p.parse_args()
    if args.checks<1 or args.seconds<60:
        raise ValueError("Require bounded low-frequency accounting checks")
    rendered=HERE/"rendered"
    submit=json.loads((rendered/"submission.json").read_text())
    ids={row["stage"]:row["job_id"] for row in submit["jobs"]}
    ids.update(qualification=submit["qualification"], finalizer=submit["finalizer"])
    for i in range(args.checks):
        query=["sacct","-X","-P","-n","-j",",".join(ids.values()),"-o","JobID,State,ExitCode,Elapsed"]
        account=subprocess.check_output([*SSH,*query],text=True,timeout=60)
        states={fields[0]:fields[1:4] for line in account.splitlines() if (fields:=line.split("|"))}
        if set(states)!=set(ids.values()):
            raise ValueError("Accounting is incomplete")
        record=dict(utc=datetime.now(timezone.utc).isoformat(),jobs={name:dict(job_id=job,state=states[job][0],
                    exit_code=states[job][1],elapsed=states[job][2]) for name,job in ids.items()})
        tmp=HERE/"progress.tmp"
        tmp.write_text(json.dumps(record,indent=2)+"\n")
        tmp.replace(HERE/"progress.json")
        print(json.dumps(record),flush=True)
        done={s for s,job in ids.items() if states[job][:2]==["COMPLETED","0:0"]}
        for cohort,label in (("original","main_r1"),("stationary","stationary_projected_r1")):
            if cohort in done:
                dest=RUNTIME/f"full_{cohort}_results"
                if not dest.exists():
                    run(OLD/"retrieve.py",cohort,dest,"--launch-dir",rendered)
                    print("Verified full native",cohort,flush=True)
                local_followups(cohort,rendered)
            if "cross_"+cohort in done and not (CROSS/"full"/label).exists():
                run(CROSS/"retrieve.py","full",label,"--launch-dir",rendered)
                print("Verified physical fields",cohort,flush=True)
        if {"original","stationary"}<=done:
            local_followups("shared",rendered)
        if any(states[job][0] not in LIVE and name not in done for name,job in ids.items()):
            print("Terminal unsuccessful job. Inspect recovery evidence before any other action.",flush=True)
            return
        if len(done)==len(ids): return
        if i+1<args.checks: time.sleep(args.seconds)


if __name__=="__main__":
    main()

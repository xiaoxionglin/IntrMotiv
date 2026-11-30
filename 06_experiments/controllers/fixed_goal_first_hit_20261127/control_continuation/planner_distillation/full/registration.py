"""Register one lightweight decision job after the student's already registered pilot score."""
import argparse
import fcntl
import json
import os
import subprocess

import schedule
from contract import FULL, PILOT, check_sources, evidence, imported, read


def dispatcher_command(dependency):
    name="student_full_decision"
    cmd=["sbatch","--parsable","--partition=cpu","--ntasks=1","--cpus-per-task=2","--mem=8G",
         "--time=00:45:00",f"--chdir={FULL}",f"--job-name={name}",f"--output={FULL}/slurm/{name}_%j.out",
         f"--error={FULL}/slurm/{name}_%j.err"]
    if dependency:
        cmd.extend(["--dependency=afterok:"+dependency,"--kill-on-invalid-dep=yes"])
    return cmd+[str(FULL/"run.sh"),"decide"]


def save(path,record):
    if path.exists():
        if read(path)!=record:
            raise ValueError(f"Conflicting earlier registration: {path.name}")
        return
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2)+"\n")
    tmp.replace(path)


def decide():
    if not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Decision runs inside a Slurm allocation")
    outcome,bindings=evidence(recompute=True)
    decision=dict(outcome=outcome,bindings=bindings,expand=outcome=="expand")
    save(FULL/"student_expansion_decision.json",decision)
    if decision["expand"]:
        schedule.submit()
    return decision


def register():
    check_sources()
    pilot_job=(PILOT/"submitted/score").read_text().strip()
    if not pilot_job.isdigit():
        raise ValueError("Student scoring job has no valid Slurm receipt")
    out=FULL/"submitted"
    out.mkdir(exist_ok=True)
    (FULL/"slurm").mkdir(exist_ok=True)
    with (out/".dispatcher.lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        path=out/"conditional_registration.json"
        if path.exists():
            rec=read(path)
            if rec["student_score_job"]!=pilot_job:
                raise ValueError("Prior dispatcher named a different student score")
            return rec
        if (PILOT/"student_pilot.json").is_file():
            # The decision job re-authenticates every pilot packet and reproduces
            # the report. It can do this after Slurm retires the original job ID.
            dep=None
        else:
            state,code=imported("frozen_schedule_status",PILOT/"schedule.py").status(pilot_job)
            if state not in ("PENDING","RUNNING","CONFIGURING","COMPLETING"):
                raise ValueError(f"Student score {pilot_job} unavailable: {state}, {code}")
            dep=pilot_job
        cmd=dispatcher_command(dep)
        job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
        if not job.isdigit():
            raise ValueError("Slurm did not return a valid dispatcher ID")
        rec=dict(student_score_job=pilot_job,dispatcher_job=job,command=cmd)
        save(path,rec)
        return rec


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--decide",action="store_true")
    mode.add_argument("--submit",action="store_true")
    args=p.parse_args()
    result=decide() if args.decide else register() if args.submit else dispatcher_command("<student-pilot-score>")
    print(json.dumps(result,indent=2))

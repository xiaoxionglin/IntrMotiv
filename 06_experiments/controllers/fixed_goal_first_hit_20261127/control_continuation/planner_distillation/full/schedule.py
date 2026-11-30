"""Review or register the conditional full student evaluation independently of the teacher."""
import argparse
import fcntl
import json
import subprocess

from contract import COHORTS, FULL, GOALS, PILOT, TABLE, WEIGHTS, check_gate, imported, imported_pilot, read


def manifest():
    from registration import dispatcher_command
    tasks=[]
    for cohort in COHORTS:
        jobs=[]
        for source in GOALS:
            name=f"{cohort}_{source}"
            jobs.append(name)
            history=[r for r in range(3) if not imported_pilot(cohort,source,r)]
            tasks.append(dict(name=name,kind="run",cohort=cohort,source=source,repeats=history,
                              new_student_commands=16*len(history),depends=[], optional_teacher_job=f"full_{cohort}_{source}"))
        tasks.append(dict(name=f"score_{cohort}",kind="score",cohort=cohort,depends=jobs))
    for item in tasks:
        deps={"afterok":[f"<{tag}>" for tag in item["depends"]]}
        if item.get("optional_teacher_job"):
            deps["afterany"]=[f"<if-active:{item['optional_teacher_job']}>"]
        item["reviewed_sbatch"]=sbatch(item,deps)
    return dict(schema="intrmotiv/full-student-expansion/v1",release=str(FULL),student_weights_sha256=WEIGHTS,
                horizon=256,commands=list(GOALS),policies_required=["distilled","blind"],
                optional_existing_complete_controls=["one_step","planned"],full_student_commands=1536,
                reused_student_pilot_commands=32,new_student_commands=1504,
                conditional_dispatcher=dispatcher_command("<student-pilot-score>"),
                blind_recovery="Only missing canonical blind groups after any registered teacher source job terminates",
                tasks=tasks)


def sbatch(item,deps):
    name=item["name"]
    launch=["sbatch","--parsable","--partition=cpu","--ntasks=1","--cpus-per-task=8","--mem=32G",
            "--time=04:00:00",f"--chdir={FULL}",f"--job-name=student_{name}",
            f"--output={FULL}/slurm/{name}_%j.out",f"--error={FULL}/slurm/{name}_%j.err"]
    conditions=[f"{kind}:"+":".join(jobs) for kind,jobs in deps.items() if jobs]
    if conditions:
        launch+=["--dependency="+",".join(conditions),"--kill-on-invalid-dep=yes"]
    return launch+[str(FULL/"run.sh"),item["kind"],item["cohort"]]+([str(item["source"])] if item["kind"]=="run" else [])


def submit():
    plan=manifest()
    if read(FULL/"manifest.json")!=plan:
        raise ValueError("Printed study plan differs from the frozen manifest")
    gate=check_gate(recompute=True)
    status=imported("pilot_schedule_for_status",PILOT/"schedule.py").status
    directory=FULL/"submitted"
    directory.mkdir(exist_ok=True)
    (FULL/"slurm").mkdir(exist_ok=True)
    with (directory/".lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        seal=FULL/"gate.json"
        if seal.exists() and read(seal)!=gate:
            raise ValueError("Earlier control evidence differs")
        if not seal.exists():
            seal.write_text(json.dumps(gate,indent=2)+"\n")
        for item in plan["tasks"]:
            rec=directory/(item["name"]+".json")
            if rec.exists():
                if read(rec)["task"]!=item or read(rec)["gate"]!=gate:
                    raise ValueError("Previous registration has different inputs")
                continue
            deps={"afterok":[],"afterany":[]}
            for prior in item["depends"]:
                job=read(directory/(prior+".json"))["job"]
                state,code=status(job)
                if state in ("PENDING","RUNNING","CONFIGURING","COMPLETING"):
                    deps["afterok"].append(job)
                elif (state,code)!=("COMPLETED","0:0"):
                    raise ValueError(f"Student prerequisite {job} returned {state}, {code}")
            if h:=item.get("optional_teacher_job"):
                teacher_job=TABLE/"submitted"/h
                if teacher_job.exists():
                    jid=teacher_job.read_text().strip()
                    state,_=status(jid)
                    if state in ("PENDING","RUNNING","CONFIGURING","COMPLETING"):
                        deps["afterany"].append(jid)
            cmd=sbatch(item,deps)
            job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
            if not job.isdigit():
                raise ValueError("Missing Slurm ID")
            tmp=rec.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(task=item,gate=gate,command=cmd,job=job),indent=2)+"\n")
            tmp.replace(rec)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submit",action="store_true")
    if ap.parse_args().submit:
        submit()
    else:
        print(json.dumps(manifest(),indent=2))

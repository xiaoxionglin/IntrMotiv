"""Rebind cohort scoring to the actual complete or Milan-qualified runs, then queue path summaries."""
import argparse
import fcntl
import os
from pathlib import Path

from repair_full import (ACTIVE, BASE, HERE, PHYSICAL, STUDENT, TABLE, TEACHER,
     active_id, clean_command, command, confirmed_family, feature, print_or_submit, read, sealed, states, tasks)


def scorer_info(group,cohort):
    if group=="table":
        folder=TEACHER/"jobs"
        return (folder/("full_"+cohort)).read_text().strip(),read(folder/("full_"+cohort+".json"))
    if group=="physical":
        r=read(PHYSICAL/"submitted"/("full_"+cohort+".json"))
        return r["job_id"],r["command"]
    r=read(STUDENT/"submitted"/("score_"+cohort+".json"))
    return r["job"],r["command"]


def path_command(group,cohort):
    root=BASE/"command_paths_20261130_r1"
    if not (root/"run.sh").is_file():
        raise ValueError("Missing authenticated path analysis release")
    return ["sbatch","--parsable","--partition=cpu","--cpus-per-task=2","--mem=6G","--time=00:40:00",
            f"--chdir={root}",f"--job-name=dg_path_{group}_{cohort}",f"--output={root}/slurm/%j.out",
            f"--error={root}/slurm/%j.err",str(root/"run.sh"),group,cohort]


def main(submit):
    confirmed_family()
    jobs=tasks()
    root=BASE/"command_paths_20261130_r1"
    import hashlib,subprocess
    if hashlib.sha256((root/"files.sha256").read_bytes()).hexdigest()!="d35e859694c2fba0baccad020789f67f6b63fe542b99e93eddddb8d550046ccc":
        raise ValueError("Path analysis provenance differs")
    subprocess.run(["sha256sum","--quiet","-c","files.sha256"],cwd=root,check=True)
    active={k:active_id(k,v["job"]) for k,v in jobs.items()}
    actual=states(active.values())
    for cohort in ("fresh","original"):
        for group in ("table","physical","student"):
            families=("table","student") if group=="student" else ("table",)
            pending=[]
            incomplete=[]
            for key,job in active.items():
                category,scope,source=key
                if category not in families or scope!=cohort:
                    continue
                state,code,node=actual.get(job,["UNKNOWN","",""])
                if state=="COMPLETED" and code=="0:0":
                    expected=144 if category=="table" else (32 if (cohort,source) in (("fresh",0),("fresh",8)) else 48)
                    if len(sealed(jobs[key]["root"],cohort,source))!=expected:
                        raise ValueError(f"Packet count differs for completed run {job}")
                elif state in ("RUNNING","COMPLETING") and "milan" in feature(node):
                    pending.append(job)
                elif state in ("PENDING","CONFIGURING") and "Features=milan " in command(["scontrol","show","job",job,"-o"]):
                    pending.append(job)
                else:
                    incomplete.append((key,job,state,node))
            if incomplete:
                print("Waiting on unresolved jobs",cohort,group,incomplete,flush=True)
                continue
            name="score_"+group+"_"+cohort
            old,original=scorer_info(group,cohort)
            old_state=states([old])[old][0]
            if old_state in ACTIVE or old_state=="COMPLETED":
                score=old
            elif old_state=="CANCELLED":
                argv=clean_command(original);argv.insert(1,"--export=ALL")
                if pending:
                    argv[1:1]=["--dependency=afterok:"+":".join(pending),"--kill-on-invalid-dep=yes"]
                score=print_or_submit(name,argv,submit,replaces=old,cohort=cohort,family=group)
            else:
                raise ValueError(f"Unexpected original scoring state for {old}: {old_state}")
            if group!="physical":
                argv=path_command(group,cohort)
                if score.startswith("<") or states([score]).get(score,["PENDING"])[0] in ACTIVE:
                    argv[1:1]=["--dependency=afterok:"+score,"--kill-on-invalid-dep=yes"]
                print_or_submit("paths_"+group+"_"+cohort,argv,submit,scoring_job=score)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--submit",action="store_true")
    if not os.environ.get("PYTHONUSERBASE","").endswith("/native_student_certificate_20261130_r1/userbase"):
        raise ValueError("Missing qualified study runtime")
    with (HERE/"repair.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main(parser.parse_args().submit)

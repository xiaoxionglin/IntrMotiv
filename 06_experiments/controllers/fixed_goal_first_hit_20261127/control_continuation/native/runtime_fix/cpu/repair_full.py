"""Resume failed same-signature runs on the verified CPU family; preserve every older job receipt."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

BASE=Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127")
HERE=BASE/"native_prefix_isa_20261130_r1"
TABLE=BASE/"action_model_native_20261130_r1"
TEACHER=BASE/"action_model_score_20261130_v2"
STUDENT=BASE/"action_model_distilled_full_20261130_r1"
PHYSICAL=BASE/"action_model_physical_20261130_r2"
ACTIVE={"PENDING","CONFIGURING","RUNNING","COMPLETING"}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(argv):
    return subprocess.check_output(list(map(str,argv)),text=True).strip()


def states(ids):
    lines=command(["sacct","-X","--noheader","-P","-j",",".join(ids),"--format=JobIDRaw,State,ExitCode,NodeList"]).splitlines()
    return {r[0]:r[1:] for line in lines if len(r:=line.split("|"))==4}


def feature(node):
    if not node or node in ("None assigned","Unknown"):
        return set()
    return set(command(["sinfo","-N","-n",node,"-h","-o","%f"]).splitlines()[0].split(","))


def print_or_submit(name,argv,submit,**metadata):
    folder=HERE/"registered"
    folder.mkdir(exist_ok=True)
    result=folder/(name+".json")
    if result.exists():
        return read(result)["job"]
    print(json.dumps(dict(name=name,command=argv,**metadata)),flush=True)
    if not submit:
        return "<"+name+">"
    with (folder/(name+".attempt")).open("x") as f:
        json.dump(dict(command=argv,**metadata),f);f.flush();os.fsync(f.fileno())
    job=command(argv).split(";")[0]
    if not job.isdigit():
        raise ValueError("Unrecognized sbatch receipt")
    with result.open("x") as f:
        json.dump(dict(job=job,command=argv,**metadata),f,indent=2)
        f.flush();os.fsync(f.fileno())
    print(json.dumps(dict(name=name,job=job)),flush=True)
    return job


def confirmed_family():
    milan=read(HERE/"milan.json")
    if ([r["cohort"] for r in milan["cases"]]!=["original","fresh"] or
            not all(r["exact"] for r in milan["cases"]) or
            milan["starts_sha256"]!=digest(TABLE/"starts/starts.pt")):
        raise ValueError("Milan must reproduce all native signature fields on both sealed examples")


def tasks():
    all_jobs={}
    for r in read(TEACHER/"full_submission.json"):
        _,cohort,source=r["stage"].split("_")
        all_jobs["table",cohort,int(source)]=dict(root=TABLE,job=r["job"],argv=r["command"])
    for cohort in ("fresh","original"):
        for source in range(16):
            row=read(STUDENT/"submitted"/f"{cohort}_{source}.json")
            all_jobs["student",cohort,source]=dict(root=STUDENT,job=row["job"],argv=row["command"])
    if len(all_jobs)!=64:
        raise ValueError("Expected both 32-source panels")
    return all_jobs


def active_id(key,original):
    dest=HERE/"registered"/("_".join(map(str,key))+".json")
    return read(dest)["job"] if dest.exists() else original


def sealed(root,cohort,source):
    packets=[]
    for record in (root/"packets"/cohort).glob(f"s{source}_r*/*/*/receipt.json"):
        data=read(record)
        if data["binding"][2:4]!=[cohort,source] or data["files"]!={"trials.jsonl":digest(record.parent/"trials.jsonl")}:
            raise ValueError(f"Invalid existing packet {record}")
        packets.append(str(record.relative_to(root)))
    return sorted(packets)


def validated_failure(root,argv,old,features):
    pattern=next(a.split("=",1)[1] for a in argv if a.startswith("--error="))
    logfile=Path(pattern.replace("%j",old))
    error=logfile.read_text()
    if ("genoa" not in features or
            "Physical observation or recurrent prefix state did not reproduce exactly" not in error):
        raise ValueError(f"Failure {old} has a different cause: {logfile}")


def clean_command(argv):
    return [arg for arg in argv if not arg.startswith(("--dependency=","--kill-on-invalid-dep=","--constraint=","--export="))]


def run(submit):
    confirmed_family()
    if (os.environ.get("PYTHONUSERBASE")!=str(BASE/"native_student_certificate_20261130_r1/userbase") or
            not str(os.environ.get("PATH")).startswith(str(BASE/"native_runtime_scipy_20261130_r1/bin")+":")):
        raise ValueError("Missing verified native runtime settings")
    jobs=tasks()
    current={key:active_id(key,r["job"]) for key,r in jobs.items()}
    observed=states(current.values())
    for key,r in jobs.items():
        family,cohort,source=key
        job=current[key]
        if job not in observed:
            raise ValueError(f"No Slurm entry for {job}")
        state,code,node=observed[job]
        if (state,code)==("COMPLETED","0:0"):
            continue
        if state=="PENDING":
            if submit:
                show=command(["scontrol","show","job",job,"-o"])
                if "JobState=PENDING " in show and "Features=milan " not in show:
                    try:
                        command(["scontrol","update","JobId="+job,"Features=milan"])
                    except subprocess.CalledProcessError:
                        if states([job])[job][0]=="PENDING":
                            raise
            continue
        if state in ACTIVE:
            continue
        if state!="FAILED" or job!=r["job"]:
            raise ValueError(f"Unexpected terminal job {job} {state} {code}")
        validated_failure(r["root"],r["argv"],job,feature(node))
        argv=clean_command(r["argv"])
        argv[1:1]=["--constraint=milan","--export=ALL"]
        # A student shares original blind packets; serialized recovery reuses the teacher's work.
        if family=="student":
            teacher=current["table",cohort,source]
            if teacher.startswith("<") or observed.get(teacher,["PENDING"])[0] in ACTIVE:
                argv[1:1]=["--dependency=afterany:"+teacher,"--kill-on-invalid-dep=yes"]
        name="_".join(map(str,key))
        current[key]=print_or_submit(name,argv,submit,replaces=job,failed_node=node,retained_packets=sealed(r["root"],cohort,source))
    return current


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--submit",action="store_true")
    with (HERE/"repair.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(p.parse_args().submit)

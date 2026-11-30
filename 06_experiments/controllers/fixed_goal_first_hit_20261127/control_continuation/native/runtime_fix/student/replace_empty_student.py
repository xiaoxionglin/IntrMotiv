"""Replace only the two failed student startup jobs and their cancelled dependent analyses."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

from replace_empty_pilot import store, write
import recover_releases as recovery


BASE = recovery.BASE
HERE = BASE / "native_student_certificate_20261130_r1"
STUDENT = BASE / recovery.STUDENT
FULL = BASE / recovery.DISPATCH
TABLE = BASE / recovery.TABLE
SCORE = BASE / recovery.SCORER
ORIGINAL = dict(source_0="8969019", source_8="8969020", score="8969021", dispatcher="8969022")


def read(path):
    return json.loads(path.read_text())


def states(jobs):
    raw = subprocess.check_output(["sacct", "-X", "--noheader", "-P", "-j", ",".join(jobs),
                                   "--format=JobIDRaw,State,ExitCode"], text=True)
    return {r[0]:r[1:] for line in raw.splitlines() if len(r := line.split("|")) == 3}


def snapshot():
    path = HERE / "original.json"
    if path.exists():
        return read(path)
    old = states(ORIGINAL.values())
    if old != {v: (["FAILED","1:0"] if k.startswith("source") else ["CANCELLED","0:0"])
               for k,v in ORIGINAL.items()} or list((STUDENT/"packets").glob("**/receipt.json")):
        raise ValueError(f"Unexpected prior outcomes or a student packet exists: {old}")
    for k in ("source_0","source_8"):
        log = (STUDENT/"slurm"/f"{k}_{ORIGINAL[k]}.err").read_text()
        if "cannot import name 'validate_legacy_certificate'" not in log:
            raise ValueError(f"Expected stationary certificate failure missing: {k}")
    pilot = read(STUDENT/"desktop_submission.json")
    full = read(FULL/"submitted/conditional_registration.json")
    ids = {r["stage"]:r["job"] for r in pilot}
    ids["dispatcher"] = full["dispatcher_job"]
    if ids != ORIGINAL or full["student_score_job"] != ORIGINAL["score"]:
        raise ValueError("Original active student IDs differ")
    commands = {r["stage"]:r["command"] for r in pilot}
    commands["dispatcher"] = full["command"]
    cert = dict(accounting=old, original=ids, commands=commands, initial_student_trajectories=0)
    store(path,cert)
    return cert


def dependencies(name, new):
    if name.startswith("source_"):
        seal = read(TABLE/"starts/receipt.json")
        if (seal["binding"] != [hashlib.sha256((TABLE/"files.sha256").read_bytes()).hexdigest()] or
                hashlib.sha256((TABLE/"starts/starts.pt").read_bytes()).hexdigest() != seal["files"]["starts.pt"]):
            raise ValueError("Invalid discovery packet")
        discovery = (TABLE/"submitted/discover").read_text().strip()
        if states([discovery]).get(discovery) != ["COMPLETED","0:0"]:
            raise ValueError("Expected the verified successful native discovery")
        return []
    if name == "dispatcher":
        return [new.get("score","<score>")]
    teacher = (SCORE/"jobs/pilot_fresh").read_text().strip()
    state = states([teacher])[teacher]
    dep = [new.get(k,"<"+k+">") for k in ("source_0","source_8")]
    if state == ["COMPLETED","0:0"]:
        gate=read(SCORE/"pilot_fresh.json")
        if gate["starts_receipt_sha256"] != hashlib.sha256((TABLE/"starts/receipt.json").read_bytes()).hexdigest():
            raise ValueError("Successful planner job lacks its authenticated pilot report")
    elif state[0] in ("PENDING","RUNNING","COMPLETING","CONFIGURING"):
        dep.append(teacher)
    else:
        raise ValueError(f"Unsuccessful planner gate {state}")
    return dep


def run(submit):
    if (Path.cwd() != HERE or os.environ.get("PYTHONUSERBASE") != str(HERE/"userbase") or
            not os.environ["PATH"].startswith(str(BASE/"native_runtime_scipy_20261130_r1/bin") + ":")):
        raise ValueError("Require the qualified student-only runtime")
    parity=read(HERE/"parity.json")
    if (parity["parity_rows"] != 256 or not parity["all_argmax_match"] or
            parity["weight_sha256"] != "8554fd46fdf3354d57b6d00ff10482d874ad19e6e52f6dd8297a9a943e39f32c"):
        raise ValueError("Native full fit fixture must match its original actions")
    for root in (STUDENT,FULL):
        recovery.verify(root,recovery.PACKAGES[root.name][2])
    old=snapshot()
    registered={}
    plans={}
    for name in ORIGINAL:
        receipt = HERE/(name+".json")
        argv = [w for w in old["commands"][name] if not w.startswith(("--dependency=", "--kill-on-invalid-dep="))]
        argv.insert(1,"--export=ALL")
        if submit and receipt.is_file():
            previous = read(receipt)
            argv = previous["command"]
            job = previous["job"]
        else:
            deps=dependencies(name,registered)
            if deps:
                argv[1:1]=["--kill-on-invalid-dep=yes","--dependency=afterok:"+":".join(deps)]
        plans[name]=argv
        if not submit:
            continue
        if not receipt.is_file():
            if any("<" in part for part in argv):
                raise ValueError("Missing confirmed dependency")
            with (HERE/(name+".attempt")).open("x") as stream:
                stream.write(json.dumps(argv));stream.flush();os.fsync(stream.fileno())
            job=subprocess.check_output(argv,text=True).strip().split(";")[0]
            if not job.isdigit():
                raise ValueError("Unrecognized sbatch response")
            store(receipt,dict(command=argv,job=job,replaces=ORIGINAL[name]))
        registered[name]=job
        if name != "dispatcher":
            pointer=STUDENT/"submitted"/name
            if pointer.read_text().strip() not in (ORIGINAL[name],job):
                raise ValueError("A newer student run exists")
            write(pointer,(job+"\n").encode(),replace=True)
        else:
            pointer=FULL/"submitted/conditional_registration.json"
            if read(pointer)["dispatcher_job"] not in (ORIGINAL[name],job):
                raise ValueError("Another conditional dispatcher exists")
            store(pointer,dict(command=argv,dispatcher_job=job,student_score_job=registered["score"]),replace=True)
        print(json.dumps(dict(stage=name,job=job,replaces=ORIGINAL[name])),flush=True)
    store(HERE/("replacement.json" if submit else "review.json"),dict(registered=registered,commands=plans))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit",action="store_true")
    with (HERE/"replacement.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(parser.parse_args().submit)

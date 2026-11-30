"""Reconcile the four failed pre-environment jobs using the unchanged native release."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import recover_releases as recovery


HERE = recovery.BASE / "native_runtime_scipy_20261130_r1"
TABLE = recovery.BASE / recovery.TABLE
SCORE = recovery.BASE / recovery.SCORER
ARCHIVE = HERE / "original"
KEYS = ("discover", "pilot_fresh_0", "pilot_fresh_8", "pilot_score")
POINTERS = [TABLE / "submitted" / name for name in KEYS[:3]] + [SCORE / "jobs/pilot_fresh"]
ORIGINAL = dict(zip(KEYS, recovery.ORIGINAL))


def write(path, data, replace=False):
    if path.exists() and path.read_bytes() == data:
        return
    if path.exists() and not replace:
        raise ValueError(f"Conflicting evidence at {path}")
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def store(path, record, replace=False):
    write(path, (json.dumps(record, indent=2) + "\n").encode(), replace)


def command(argv):
    return subprocess.check_output(argv, text=True).strip()


def snapshot():
    ARCHIVE.mkdir(exist_ok=True)
    if (ARCHIVE / "initial.json").is_file():
        return json.loads((ARCHIVE / "initial.json").read_text())
    ids = [p.read_text().strip() for p in POINTERS]
    if ids != list(recovery.ORIGINAL):
        raise ValueError("Unexpected current job receipt before archiving failed originals")
    output = command(["sacct", "-X", "--noheader", "-P", "-j", ",".join(ids),
                      "--format=JobIDRaw,State,ExitCode,Start,End,Elapsed"])
    accounted = [r.split("|") for r in output.splitlines()]
    actual = {r[0]: r[1:3] for r in accounted}
    if actual != {j: (["FAILED", "2:0"] if i == 0 else ["CANCELLED","0:0"]) for i,j in enumerate(ids)}:
        raise ValueError(f"Expected failed discovery and cancelled dependents, saw {accounted}")
    if (TABLE / "starts").exists() or list((TABLE / "packets").glob("**/receipt.json")):
        raise ValueError("This corrective submission applies only before any starts or packets exist")
    source = (TABLE / "slurm/discover_8967780.out").read_bytes()
    if b"No module named 'scipy'" not in source:
        raise ValueError("Expected SciPy import failure was absent from the real job log")
    write(ARCHIVE / "discover_8967780.out", source)
    jobs = json.loads((TABLE / "pilot_submission.json").read_text())
    rows = {r["stage"]:r["command"] for r in jobs}
    if [r["job"] for r in jobs] != ids[:3]:
        raise ValueError("Pilot job manifest no longer matches the archived job IDs")
    rows["pilot_score"] = json.loads((SCORE / "jobs/pilot_fresh.json").read_text())
    frozen = dict(old=ORIGINAL, accounting=accounted, commands=rows, original_completed_packets=0,
                  original_start_bundles=0, original_science_trials=0)
    store(ARCHIVE / "initial.json", frozen)
    return frozen


def replacement_command(name, argv, registered):
    out = []
    for item in argv:
        if item.startswith("--dependency=afterok:"):
            jobs = item.split(":")[1:]
            reverse = {j:k for k,j in ORIGINAL.items()}
            out.append("--dependency=afterok:" + ":".join(registered.get(reverse[j], "<" + reverse[j] + ">") for j in jobs))
        elif name == "discover" and item.startswith("--time="):
            out.append("--time=02:00:00")
        else:
            out.append(item)
    out.insert(1,"--export=ALL")
    return out


def register_pilot(submit):
    old=snapshot()
    registered={}
    reviewed={}
    for name, pointer in zip(KEYS,POINTERS):
        argv = replacement_command(name,old["commands"][name],registered)
        reviewed[name]=argv
        if not submit:
            continue
        result=HERE/(name+".json")
        if not result.is_file():
            if pointer.read_text().strip() != ORIGINAL[name] or any("<" in x for x in argv):
                raise ValueError(f"Unexpected prior or unresolved replacement for {name}")
            marker=HERE/(name+".attempt")
            with marker.open("x") as stream:
                stream.write(json.dumps(argv))
                stream.flush()
                os.fsync(stream.fileno())
            job=command(argv).split(";")[0]
            if not job.isdigit():
                raise ValueError(f"Uncertain sbatch result for {name}: {job}")
            store(result,dict(job=job,command=argv,replaces=ORIGINAL[name]))
        receipt=json.loads(result.read_text())
        if receipt["command"] != argv or receipt["replaces"] != ORIGINAL[name]:
            raise ValueError(f"Prior replacement command disagrees for {name}")
        registered[name]=receipt["job"]
        if pointer.read_text().strip() not in (ORIGINAL[name],registered[name]):
            raise ValueError(f"Unexpected live pointer {pointer}")
        write(pointer,(registered[name]+"\n").encode(),replace=True)
        if name == "pilot_score":
            store(SCORE/"jobs/pilot_fresh.json",argv,replace=True)
        print(json.dumps(dict(stage=name, replacement=registered[name], original=ORIGINAL[name])),flush=True)
    return dict(registered=registered,reviewed=reviewed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--submit",action="store_true")
    args=p.parse_args()
    if (Path.cwd() != HERE or os.environ.get("PYTHONUSERBASE") != str(HERE/"userbase") or
            os.environ["PATH"].split(os.pathsep)[0] != str(HERE/"bin")):
        raise ValueError("Require the verified NEMO runtime and accounting wrapper")
    recovery.verify(TABLE,"178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576")
    recovery.verify(SCORE,"3322e8d00eeb26e624d06fa69e5ca9e1be02418baf80aadae9afdadb75117207")
    for name in (recovery.STUDENT,recovery.DISPATCH):
        recovery.verify(recovery.BASE/name,recovery.PACKAGES[name][2])
    with (HERE/"registration.lock").open("a") as lock:
        import fcntl
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        report=register_pilot(args.submit)
        if args.submit:
            for name in (recovery.STUDENT,recovery.DISPATCH):
                report[name]=recovery.register(name)
                print(json.dumps({name:report[name]}),flush=True)
        store(HERE/("replacement.json" if args.submit else "review.json"),report)
        print(json.dumps(report))


if __name__=="__main__":
    main()

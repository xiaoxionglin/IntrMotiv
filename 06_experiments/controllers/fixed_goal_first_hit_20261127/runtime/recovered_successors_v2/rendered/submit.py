"""Inspect or submit the six reviewed successors within their immutable NEMO release."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def commands(launch, finalized_by, submit):
    """Inject only real job IDs returned by Slurm into later dependencies."""
    parents = {"merge":"finalizer", "candidate":"merge", "original":"merge", "stationary":"candidate",
               "cross_original":"original", "cross_stationary":"stationary"}
    ids = {"finalizer": finalized_by}
    for stage, parent in parents.items():
        deps = [ids[parent]]
        command = ["sbatch","--parsable","--dependency=afterok:"+":".join(deps),str(launch/(stage+".sbatch"))]
        ids[stage] = submit(stage, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("print","qualify","submit"))
    parser.add_argument("--manifest",required=True)
    parser.add_argument("--finalizer",default="FINALIZER_JOB")
    parser.add_argument("--qualification")
    args = parser.parse_args()
    launch = Path(__file__).resolve().parent
    env = json.loads((launch/"environment.json").read_text())
    if digest(launch/"source.sha256") != args.manifest:
        raise ValueError("Different rendered v2 source")
    subprocess.run(["sha256sum","--check","--quiet","source.sha256"],cwd=launch,check=True)
    if args.mode == "print":
        def render(stage, command):
            print(json.dumps({"stage":stage,"command":command}))
            return stage.upper()+"_JOB"
        commands(Path(env["launch"]), args.finalizer, render)
        return
    if launch != Path(env["launch"]) or Path(env["workspace"]) not in launch.parents:
        raise ValueError("Submission must run in the advertised NEMO workspace")
    # Closely bounded retries leave an inspectable partial receipt and never recreate earlier jobs.
    path = launch/("qualification_submission.json" if args.mode=="qualify" else "submission.json")
    if path.exists():
        raise FileExistsError(f"Inspect the existing recorded attempt {path}")
    record = dict(schema="intrmotiv/recovered-successors-submission/v2", source_manifest_sha256=args.manifest, jobs=[])
    if args.mode == "submit":
        if not args.finalizer.isdigit() or not args.qualification or not args.qualification.isdigit():
            raise ValueError("Require reviewed recovery finalizer and completed qualification IDs")
        ids = [args.finalizer,args.qualification,"8950237","8963433","8963434","8963435","8963436",
               "8963445","8963446","8963449","8963450","8963490","8963491"]
        accounting = subprocess.check_output(["sacct","-X","-P","-n","-j",",".join(ids),"-o","JobID,State,ExitCode,Elapsed"],text=True)
        rows = {line.split("|")[0]:line.split("|")[1:3] for line in accounting.splitlines()}
        qual = json.loads((launch/"qualification_submission.json").read_text())
        if (qual["jobs"][0]["job_id"] != args.qualification or rows[args.qualification] != ["COMPLETED","0:0"]
                or rows[args.finalizer][0] not in ("PENDING","RUNNING","COMPLETING","COMPLETED")
                or rows[args.finalizer][0]=="COMPLETED" and rows[args.finalizer][1]!="0:0"):
            raise ValueError("Unqualified recovery or unsuccessful predecessor")
        prior = json.loads((launch/"bundle.json").read_text())
        for job in prior["jobs"]:
            if job["mode"]=="native":
                if rows[job["job_id"]] != ["COMPLETED","0:0"] or digest(Path(job["output"])/"summary.json") != job["summary_sha256"]:
                    raise ValueError("Previously completed native singleton changed")
        if any(rows[job] != ["FAILED","134:0"] for job in prior["prior_aborted_jobs"]):
            raise ValueError("Unexpected earlier native job state")
        queue = subprocess.check_output(["squeue","-h","-j",",".join(ids[7:]),"-o","%i|%T|%R|%E"],text=True)
        edges={"8963445":"8963434","8963446":"8963445","8963449":"8963445","8963450":"8963446","8963490":"8963449","8963491":"8963450"}
        for job, parent in edges.items():
            if rows[job][0]=="PENDING":
                if not any(line.startswith(job+"|PENDING|") and ("afterok:"+parent in line or
                    parent in line.partition("afterok:")[2]) for line in queue.splitlines()):
                    raise ValueError("Original dependency chain no longer matches")
            elif rows[job][0] not in ("CANCELLED","FAILED","TIMEOUT"):
                raise ValueError("Old dependent stage may have run. Inspect before another release.")
        for directory in (*env["cohort_outputs"].values(),*env["crossings"].values()):
            if Path(directory).exists():
                raise FileExistsError(directory)
        for cohort in ("original","stationary"):
            root = Path(env["cohort_outputs"][cohort]).parent
            if (root/env["recovered_source_shard"]).exists():
                raise FileExistsError(root/env["recovered_source_shard"])
        record.update(qualification=args.qualification, finalizer=args.finalizer, original_chain_accounting=accounting,
                      original_queue=queue, renders={c:digest(launch/f"slurm/{c}_commands_{args.qualification}.json") for c in ("original","stationary")})
    with path.open("x") as out:
        json.dump(record,out)
    def send(stage, command):
        proc = subprocess.run(command, cwd=launch, text=True, capture_output=True)
        job = dict(stage=stage,cohort=stage if stage in ("original","stationary") else None,command=command,
                   utc=datetime.now(timezone.utc).isoformat(),script_sha256=digest(launch/(stage+".sbatch")),
                   stdout=proc.stdout,stderr=proc.stderr,returncode=proc.returncode,job_id=proc.stdout.strip().split(";")[0])
        record["jobs"].append(job)
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(record,indent=2)+"\n")
        temp.replace(path)
        proc.check_returncode()
        if not job["job_id"].isdigit():
            raise ValueError("Invalid returned Slurm job ID; inspect before proceeding")
        return job["job_id"]
    if args.mode == "qualify":
        send("qualify", ["sbatch","--parsable",str(launch/"qualify.sbatch")])
    else:
        commands(launch,args.finalizer,send)
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    main()

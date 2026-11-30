"""Submit just two 16-command interventions and a model-free matched pilot comparison."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "action_model_native_20261130_r1"
V2 = HERE.parent / "action_model_score_20261130_v2"


def status(job):
    rows = subprocess.check_output(["sacct", "-XnhP", "-j", job, "--format=JobIDRaw,State,ExitCode"], text=True)
    for line in rows.splitlines():
        identity, state, code = line.split("|")[:3]
        if identity == job:
            return state, code
    if job in subprocess.check_output(["squeue","-h","-j", job,"-o","%i"],text=True).split():
        return "PENDING", "0:0"
    raise ValueError("Job has no verifiable live or accounted identity")


def dependencies(jobs, artifact):
    remaining = []
    for job in jobs:
        state, code = status(job)
        if (state, code) == ("COMPLETED","0:0"):
            artifact(job)
        elif state in ("PENDING","RUNNING","CONFIGURING","COMPLETING"):
            remaining.append(job)
        else:
            raise ValueError(f"Invalid prerequisite {job}: {state}, {code}")
    return remaining


def completed_discovery(job):
    sealed = TABLE / "starts"
    receipt=json.loads((sealed / "receipt.json").read_text())
    if (hashlib.sha256((sealed / "starts.pt").read_bytes()).hexdigest() != receipt["files"]["starts.pt"]
            or receipt["binding"] != [hashlib.sha256((TABLE / "files.sha256").read_bytes()).hexdigest()]):
        raise ValueError("Unavailable sealed starts after completed discovery")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    subprocess.run(["sha256sum","-c","--quiet","files.sha256"],check=True,cwd=HERE)
    discovery = (TABLE / "submitted/discover").read_text().strip()
    pilot_control = (V2 / "jobs/pilot_fresh").read_text().strip()
    rows = []
    submitted = HERE / "submitted"
    submitted.mkdir(exist_ok=True)
    with (submitted / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
        student_jobs=[]
        for name in ("source_0","source_8","score"):
            if name == "score":
                def completed(job):
                    if job == pilot_control:
                        if not (V2 / "pilot_fresh.json").is_file():
                            raise ValueError("Missing original pilot comparison")
                    else:
                        # The scorer subsequently verifies the 16 bindings and hashes per source.
                        source = [0,8][student_jobs.index(job)]
                        if any(not (HERE / "packets/fresh" / f"s{source}_r0/distilled" / str(g) / "receipt.json").is_file()
                               for g in range(16)):
                            raise ValueError("Missing completed student packets")
                dep = dependencies([pilot_control, *student_jobs], completed) if args.submit else [pilot_control,"<student-0>","<student-8>"]
            else:
                dep = dependencies([discovery], completed_discovery) if args.submit else [discovery]
            cmd = ["sbatch", "--parsable", "--partition=cpu", "--ntasks=1", "--cpus-per-task=4", "--mem=16G", "--time=02:00:00",
                   f"--chdir={HERE}", "--job-name=gcrl_student_" + name,
                   f"--output={HERE}/slurm/{name}_%j.out", f"--error={HERE}/slurm/{name}_%j.err"]
            if dep:
                cmd += ["--kill-on-invalid-dep=yes","--dependency=afterok:" + ":".join(dep)]
            cmd += [str(HERE / "run.sh"), name.split("_")[-1]]
            result = dict(stage=name, command=cmd)
            if args.submit:
                path=submitted / name
                if not path.exists():
                    job=subprocess.check_output(cmd,text=True).strip().split(";")[0]
                    if not job.isdigit():
                        raise ValueError("Missing job ID")
                    path.write_text(job+"\n")
                result["job"]=path.read_text().strip()
                if name != "score":
                    student_jobs.append(result["job"])
            rows.append(result)
    print(json.dumps(rows,indent=2))


if __name__ == "__main__":
    main()

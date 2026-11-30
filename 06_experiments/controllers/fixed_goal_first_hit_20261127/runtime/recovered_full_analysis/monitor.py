"""Bounded, read-only Slurm accounting monitor for this recovery chain."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import time

IDS = ("8963433","8963434","8963435","8963436","8963445","8963446","8963449","8963450","8963490","8963491")
LIVE = {"PENDING","RUNNING","CONFIGURING","COMPLETING","SUSPENDED","RESIZING","REQUEUED"}
ROOT = Path(__file__).resolve().parent
DESKTOP_PYTHON = "/home/xiaoxiong/miniforge3/envs/SF_git/bin/python"
SSH = ["ssh","-F","/dev/null","-o","IdentityAgent=none","-o","IdentitiesOnly=yes","-o","BatchMode=yes",
       "-o","ConnectTimeout=15","-i",str(Path.home()/".ssh/id_ed25519_NEMO2_v2"),
       "fr_xl1014@nemo2-login.nemo.uni-freiburg.de"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checks", type=int, default=24)
    parser.add_argument("--seconds", type=int, default=180)
    args = parser.parse_args()
    if args.checks < 1 or args.seconds < 60:
        raise ValueError("Require bounded polling with at least a minute between checks")
    for i in range(args.checks):
        query = "sacct -X -P -n -j "+",".join(IDS)+" -o JobID,State,ExitCode,Elapsed"
        result = subprocess.run(SSH+[query],capture_output=True,text=True,timeout=50)
        if result.returncode:
            print(result.stderr,flush=True)
            raise SystemExit(result.returncode)
        states = {}
        for line in result.stdout.splitlines():
            job,state,code,elapsed = line.rstrip("|").split("|")
            states[job] = dict(state=state, exit_code=code, elapsed=elapsed)
        if set(states) != set(IDS):
            raise RuntimeError("Incomplete Slurm accounting response; inspect before renewal")
        record = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),jobs=states)
        temp = ROOT/"progress.tmp"
        temp.write_text(json.dumps(record,indent=2)+"\n")
        os.replace(temp, ROOT/"progress.json")
        print(json.dumps(record),flush=True)
        if any(row["state"] not in LIVE and (row["state"],row["exit_code"]) != ("COMPLETED","0:0")
               for row in states.values()):
            print("Terminal unsuccessful job. Inspect accounting and stderr.",flush=True)
            return
        for job, cohort in (("8963449","original"),("8963450","stationary")):
            destination = ROOT.parent/f"full_{cohort}_results"
            if states[job]["state"] == "COMPLETED" and not destination.exists():
                subprocess.run([os.sys.executable,str(ROOT/"retrieve.py"),cohort,str(destination)],check=True)
                print(f"Verified {cohort} artifacts in {destination}",flush=True)
            if destination.is_dir() and not (ROOT.parent/"full_local_followups"/cohort/"completion.json").exists():
                subprocess.run([DESKTOP_PYTHON,str(ROOT/"complete_local.py"),cohort],check=True)
        dirs = [ROOT.parent/f"full_{cohort}_results" for cohort in ("original","stationary")]
        if all(d.is_dir() for d in dirs) and not (ROOT.parent/"full_local_followups/shared/completion.json").exists():
            subprocess.run([DESKTOP_PYTHON,str(ROOT/"complete_local.py"),"shared"],check=True)
        crossings = ROOT.parents[1]/"multifield_command/physical_crossings"
        for job,cohort in (("8963490","main_r1"),("8963491","stationary_projected_r1")):
            if states[job]["state"] == "COMPLETED" and not (crossings/"full"/cohort).exists():
                subprocess.run([os.sys.executable,str(crossings/"retrieve.py"),"full",cohort],check=True)
                print(f"Verified physical crossings for {cohort}",flush=True)
        if all(row["state"]=="COMPLETED" for row in states.values()):
            return
        if i+1<args.checks:
            time.sleep(args.seconds)


if __name__ == "__main__":
    main()

"""Retrieve compute qualification receipts and compare all ten reducer commands with the local review."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

from transfer import HERE, SSH, write_receipt

REMOTE = """
import hashlib,json,pathlib,subprocess,sys
p=pathlib.Path(sys.argv[1]);job=sys.argv[2]
acc=subprocess.check_output(["sacct","-X","-P","-n","-j",job,"-o","JobID,State,ExitCode,Elapsed"],text=True)
state=acc.strip().split("|")
rec=dict(accounting=acc,job=job,files={})
if state[1] not in ("PENDING","RUNNING","COMPLETING","CONFIGURING"):
    names=[f"qualify_{job}.out",f"qualify_{job}.err"]+[f"{c}_commands_{job}.json" for c in ("original","stationary")]
    for name in names:
        path=p/"slurm"/name
        if path.is_file():
            raw=path.read_bytes()
            if len(raw)>100000: raise ValueError("Unexpected qualification log size")
            rec["files"][name]=dict(sha256=hashlib.sha256(raw).hexdigest(),text=raw.decode())
print(json.dumps(rec))
"""


def main():
    folder = HERE/"rendered"
    env = json.loads((folder/"environment.json").read_text())
    q = json.loads((folder/"qualification_submission.json").read_text())
    job=q["jobs"][0]["job_id"]
    if not job.isdigit(): raise ValueError("Invalid qualification job")
    query=shlex.join(["python3","-c",REMOTE,env["launch"],job])
    result=subprocess.run([*SSH,query],text=True,capture_output=True)
    if result.returncode:
        print(result.stderr); raise SystemExit(result.returncode)
    rec=json.loads(result.stdout)
    status=rec["accounting"].strip().split("|")
    print(rec["accounting"].strip())
    if status[1] in ("PENDING","RUNNING","COMPLETING","CONFIGURING"): return
    store=folder/"slurm"
    store.mkdir(exist_ok=True)
    for name,info in rec["files"].items():
        data=info["text"].encode()
        if hashlib.sha256(data).hexdigest()!=info["sha256"]: raise ValueError("Corrupt qualification transfer")
        (store/name).write_bytes(data)
    if status[:3]!=[job,"COMPLETED","0:0"]:
        print((store/f"qualify_{job}.err").read_text()[-3000:]); raise SystemExit(1)
    for cohort in ("original","stationary"):
        local=json.loads(subprocess.check_output([sys.executable,str(folder/"run_cohort.py"),cohort,"--print-only"]))
        def relocated(arg):
            if arg==sys.executable: return "/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python"
            return arg.replace(str(folder),env["launch"]).replace(str(HERE),str(Path(env["launch"]).parent))
        expected=[[relocated(a) for a in cmd] for cmd in local]
        actual=json.loads((store/f"{cohort}_commands_{job}.json").read_text())
        if expected!=actual: raise ValueError("Printed compute-node reducer commands differ from the rendered plan")
    write_receipt(folder/"qualification.json",dict(accounting=rec["accounting"],files={k:v["sha256"] for k,v in rec["files"].items()},
            source_manifest_sha256=q["source_manifest_sha256"],matched_commands=10))
    print((store/f"qualify_{job}.out").read_text().strip())


if __name__=="__main__":
    main()

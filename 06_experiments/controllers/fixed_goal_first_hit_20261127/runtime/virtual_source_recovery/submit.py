"""Stage one immutable bundle; submit only the missing merge and its dependent candidate."""
from pathlib import Path
import argparse
import base64
import json
import subprocess

ROOT = Path(__file__).resolve().parent
REMOTE = r'''
import base64, datetime, hashlib, json, os, pathlib, subprocess, sys
from pathlib import Path
d = json.load(sys.stdin)
launch = d["launch"]
folder = Path(launch["staging"])
if not str(folder).startswith("/work/classic/fr_xl1014-corridor-geometry/"):
    raise ValueError("Non-workspace launch")
def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
if d["operation"] == "stage":
    folder.mkdir(exist_ok=False)
    for name, contents in d["payloads"].items():
        path = folder/name
        assert path.parent == folder
        path.write_bytes(base64.b64decode(contents,validate=True))
        assert hash_file(path) == launch["file_hashes"][name]
    (folder/"launch.json").write_text(json.dumps(launch,indent=2)+"\n")
else:
    assert json.loads((folder/"launch.json").read_text()) == launch
for name, digest in launch["file_hashes"].items():
    assert hash_file(folder/name) == digest
main = folder.parent
stationary = Path(launch["new_candidate"]).parent
assert not Path(launch["new_candidate"]).exists() and not Path(launch["merged_original"]).exists()
assert hash_file(main/"original_recovery_20261130/bundle.json") == launch["original_recovery_bundle_sha256"]
anchors = json.loads((folder/"anchors.json").read_text())
for name, ids in anchors.items():
    summary = main/name/"summary.json"
    assert hash_file(summary) == ids["summary_sha256"] and json.loads(summary.read_text())["trials_sha256"] == ids["trials_sha256"]
assert hash_file(stationary/"fit/metadata.json") == "aa394c4e28d13f02759b704d7e72ae63117ac561b64365835a63e84b52e40d8e"
assert hash_file(stationary/"launch_v3/evaluate_03.sbatch") == launch["original_stationary_job_script_sha256"]
jobids=launch["original_source_recovery_job_ids"]
account = subprocess.check_output(["sacct","-X","-j",",".join(jobids + ["8951059"]),"--format=JobID,State,ExitCode","-Pn"],text=True)
states={row[0]:row[1:] for row in (line.rstrip("|").split("|") for line in account.splitlines())}
assert states["8951059"] == ["COMPLETED","0:0"]
live=[]
for job in jobids:
    if states[job] == ["COMPLETED","0:0"]:
        continue
    if states[job][0] not in ("PENDING","RUNNING","CONFIGURING","COMPLETING"):
        raise ValueError(f"Original recovery dependency {job}:{states[job]}")
    live.append(job)
def cmd(script,deps):
    return ["sbatch","--parsable",*(["--dependency=afterok:"+":".join(deps)] if deps else []),str(folder/script)]
receipt = dict(accounting=account, logical_original_dependencies=jobids, currently_live_dependencies=live,
               operation=d["operation"], sha256=launch["file_hashes"],jobs=[])
if d["operation"] == "stage":
    receipt["commands"]=[cmd("merge.sbatch",live),cmd("stationary.sbatch",["MERGE_ID"])]
else:
    if (folder/"submission.json").exists():
        raise FileExistsError("Submission already attempted; inspect receipts before any new action")
    def save():
        tmp=folder/"submission.tmp"
        tmp.write_text(json.dumps(receipt,indent=2)+"\n")
        tmp.replace(folder/"submission.json")
    save()
    for name,deps in [("merge",live),("stationary",None)]:
        argv=cmd(name+".sbatch",deps if deps is not None else [receipt["jobs"][0]["job_id"]])
        result=subprocess.run(argv,text=True,capture_output=True)
        job=dict(name=name,argv=argv,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,
                 utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        receipt["jobs"].append(job)
        if result.returncode == 0:
            job["job_id"]=result.stdout.strip().split(";")[0]
        save()
        if result.returncode or not job["job_id"].isdigit():
            print(json.dumps(receipt));sys.exit(1)
print(json.dumps(receipt))
'''
if __name__ == "__main__":
    import shlex
    parser = argparse.ArgumentParser()
    parser.add_argument("operation",choices=["stage","submit"])
    args = parser.parse_args()
    launch = json.loads((ROOT / "launch.json").read_text())
    data=dict(operation=args.operation,launch=launch)
    if args.operation=="stage":
        data["payloads"]={name:base64.b64encode((ROOT/name).read_bytes()).decode("ascii") for name in launch["file_hashes"]}
    ssh=["ssh","-F","/dev/null","-o","IdentityAgent=none","-o","IdentitiesOnly=yes","-o","BatchMode=yes","-o","ConnectTimeout=15","-i",str(Path.home()/".ssh/id_ed25519_NEMO2_v2"),"fr_xl1014@nemo2-login.nemo.uni-freiburg.de","python3 -c "+shlex.quote(REMOTE)]
    r=subprocess.run(ssh,input=json.dumps(data),text=True,capture_output=True)
    evidence=ROOT/(args.operation+"_receipt.json")
    evidence.write_text(json.dumps(dict(returncode=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2)+"\n")
    print(r.stdout);print(r.stderr)
    raise SystemExit(r.returncode)

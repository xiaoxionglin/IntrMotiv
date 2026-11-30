"""Stage or explicitly trigger the reviewed successors once their predecessor is known."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
SSH = ["ssh","-F","/dev/null","-o","IdentityAgent=none","-o","IdentitiesOnly=yes","-o","BatchMode=yes",
       "-o","ConnectTimeout=15","-i",str(Path.home()/".ssh/id_ed25519_NEMO2_v2"),"fr_xl1014@nemo2-login.nemo.uni-freiburg.de"]
STAGE = """
import base64, hashlib, json, os, pathlib, re, subprocess, sys, tempfile
d=json.load(sys.stdin)
out=pathlib.Path(d["release"])
base=pathlib.Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127")
if out!=base/"complete_panel_recovery_v2": raise ValueError("Unexpected destination")
dig=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
if not out.exists():
    with tempfile.TemporaryDirectory(dir=base,prefix=".successors-v2-") as temporary:
        stage=pathlib.Path(temporary)/"payload"
        stage.mkdir()
        for key,blob in d["files"].items():
            if not re.fullmatch(r"[A-Za-z0-9_.]+",key): raise ValueError("Unexpected filename")
            path=stage/key
            path.write_bytes(base64.b64decode(blob,validate=True))
        assert dig(stage/"source.sha256")==d["expected"]
        subprocess.run(["sha256sum","--check","--status","source.sha256"],cwd=stage,check=True)
        (stage/"slurm").mkdir()
        os.rename(stage,out)
if dig(out/"source.sha256")!=d["expected"]: raise ValueError("Existing stage differs")
subprocess.run(["sha256sum","--check","--status","source.sha256"],cwd=out,check=True)
for name,expected in json.loads((out/"environment.json").read_text())["upstream_sha256"].items():
    p=pathlib.Path(name)
    if dig(p)!=expected: raise ValueError("Frozen upstream source inventory changed")
    subprocess.run(["sha256sum","--check","--status",p.name],cwd=p.parent,check=True)
print(json.dumps(dict(staged=str(out),source_manifest_sha256=d["expected"],files=len(d["files"]))))
"""


def write_receipt(path, data):
    payload = json.dumps(data,indent=2)+"\n"
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f"Refusing to replace different receipt {path}")
        return
    with path.open("x") as out:
        out.write(payload)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation",choices=("stage","qualify","submit"))
    p.add_argument("--rendered",type=Path,default=HERE/"rendered")
    p.add_argument("--finalizer")
    p.add_argument("--qualification")
    args = p.parse_args()
    folder = args.rendered
    if any(row["mode"] not in ("native","command_blocks") for row in json.loads((folder/"bundle.json").read_text())["jobs"]):
        raise ValueError("Unfinished source panel. A preview cannot be staged or executed.")
    launch = Path(json.loads((folder/"environment.json").read_text())["launch"])
    sha_file = folder/"source.sha256"
    checksum=hashlib.sha256(sha_file.read_bytes()).hexdigest()
    subprocess.run(["sha256sum","--check","--status","source.sha256"],cwd=folder,check=True)
    payload=None
    if args.operation=="stage":
        names=[line.split("  ",1)[1] for line in sha_file.read_text().splitlines()]+["source.sha256"]
        payload=json.dumps(dict(release=str(launch), expected=checksum,
                               files={n:base64.b64encode((folder/n).read_bytes()).decode() for n in names}))
        command=["python3","-c",STAGE]
    else:
        command=["python3",str(launch/"submit.py"),args.operation,"--manifest",checksum]
        if args.operation=="submit":
            if not args.finalizer or not args.qualification:
                raise ValueError("Supply reviewed native finalizer and qualification jobs")
            command.extend(["--finalizer",args.finalizer,"--qualification",args.qualification])
    result=subprocess.run(SSH+[shlex.join(command)],input=payload,capture_output=True,text=True,timeout=120)
    if result.returncode:
        print(result.stderr)
        print(result.stdout)
        raise SystemExit(result.returncode)
    receipt=json.loads(result.stdout)
    name={"stage":"stage_receipt","qualify":"qualification_submission","submit":"submission"}[args.operation]
    write_receipt(folder/(name+".json"),receipt)
    print(json.dumps(receipt,indent=2))


if __name__=="__main__":
    main()

"""Build a byte-reproducible full-student release with the reviewed plan and scorer arithmetic."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

from contract import HERE
from schedule import manifest


def build(output):
    names=("contract.py","worker.py","schedule.py","score_full.py","run.sh",
           "physical.py","registration.py","test_physical.py","test_full.py","protocol.md","manifest.json")
    content={n:(HERE/n).read_bytes() for n in names}
    if json.loads(content["manifest.json"]) != manifest():
        raise ValueError("Regenerate and review print-only manifest before bundling")
    shared=(HERE.parents[1]/"physical_audit/score.py").read_bytes()
    if hashlib.sha256(shared).hexdigest() != "abf80748dd1fbee701423692e35f1c28c764361c8190f4681e1b9ff47c12ec46":
        raise ValueError("Physical scoring source differs from the independently prepared release")
    content["table_physical_score.py"]=shared
    project=next(p for p in HERE.parents if (p/"hpc_runs/first_hit_control").is_dir())
    content["overlay/command_metrics.py"]=(project/"hpc_runs/first_hit_control/command_metrics.py").read_bytes()
    listing="".join(hashlib.sha256(v).hexdigest()+"  "+k+"\n" for k,v in sorted(content.items())).encode()
    content["files.sha256"]=listing
    with tarfile.open(output,"w") as tar:
        for name,data in sorted(content.items()):
            info=tarfile.TarInfo(name)
            info.size=len(data)
            info.mode=0o755 if name.endswith(".sh") else 0o644
            tar.addfile(info,io.BytesIO(data))
    return dict(archive_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                listing_sha256=hashlib.sha256(listing).hexdigest(),members=sorted(content))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    print(json.dumps(build(p.parse_args().output),indent=2))

"""Bind the retrospective branch selection to the four original archived histories."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

from worker import CONTROLS, command, digest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from historical_prefix.archive import ARCHIVE_SHA256, load_archive, signature_hash


def sample(row,t):
    vector=row["dg"][t]
    return dict(pose=row["poses"][t],dg=vector.tolist(),winner=[int(np.argmax(vector))] if vector.max()>0 else [])


def inputs(archive):
    starts, paths, _ = load_archive(archive)
    manifest=json.loads((HERE.parent/"historical_prefix/inputs.json").read_text())
    receipt=json.loads((HERE.parents[1]/"runtime/command_recovery/completed/source_14/recovery_receipt.json").read_text())
    donor=json.loads((HERE.parent/"behavior_propensity/fit/report.json").read_text())["binding"]
    records=[]
    for key,positive in CONTROLS.items():
        source,repeat=key
        panel=[r for r in paths if (r["source"],r["repeat"])==key and r["actions"]]
        start=starts[key]
        [binding]=[r for r in manifest["starts"] if source in r["sources"]]
        branches={}
        for row in panel:
            a=str(row["actions"][0])
            entry=branches.setdefault(a,dict(post=sample(row,1),historical_trials=0,witness=None))
            if entry["post"]!=sample(row,1) or sample(row,0)!=sample(panel[0],0):
                raise ValueError("Conflicting factual next DG or pose")
            entry["historical_trials"]+=1
            if entry["witness"] is None or row["command"]==11:
                entry["witness"]=[row["policy"],row["command"]]
        if len(panel)!=45 or set(branches)!={"0","3","4"} or branches[str(positive)]["post"]["winner"]!=[11]:
            raise ValueError("Retrospective primitive-action support changed")
        records.append(dict(source=source,repeat=repeat,seed=start["seed"],prefix=start["prefix"],
                            positive_action=positive,signature_sha256=signature_hash(start["signature"]),
                            matched_starts_path=binding["path"],matched_starts_sha256=binding["sha256"],
                            initial=sample(panel[0],0),archived=branches))
    if digest(HERE.parents[1]/"runtime/command_recovery/adapter.py")!=receipt["adapter_sha256"]:
        raise ValueError("Different historical native recovery engine")
    return dict(archive_sha256=ARCHIVE_SHA256,engine_sha256=receipt["adapter_sha256"],engine_plan_sha256=receipt["plan_sha256"],
                donor_config=donor["donor_config"],donor_checkpoint=donor["donor_checkpoint"],starts=records)


def bundle(output):
    data={n:(HERE/n).read_bytes() for n in ("inputs.json","protocol.md","run.sh","worker.py","test_branch_worker.py")}
    data["review.json"]=(json.dumps(command(),indent=2)+"\n").encode()
    data["files.sha256"]="".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k,v in sorted(data.items())).encode()
    with tarfile.open(output,"w") as tar:
        for name,raw in sorted(data.items()):
            item=tarfile.TarInfo(name)
            item.mode=0o755 if name.endswith(".sh") else 0o644
            item.size=len(raw)
            tar.addfile(item,io.BytesIO(raw))
    return dict(archive_sha256=digest(output),files_sha256=hashlib.sha256(data["files.sha256"]).hexdigest(),
                command=command())


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",required=True,type=Path)
    parser.add_argument("--bundle",required=True,type=Path)
    args=parser.parse_args()
    (HERE/"inputs.json").write_text(json.dumps(inputs(args.archive),indent=2)+"\n")
    print(json.dumps(bundle(args.bundle),indent=2))

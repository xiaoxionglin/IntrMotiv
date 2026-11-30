"""Apply the existing physical prefix scorer to the seed-disjoint fresh teacher panel."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch

from analyze import CHECKPOINT, CONFIG, GOALS, PILOT, POLICIES, TABLE, WEIGHTS, known_start
from hpc_runs.first_hit_control.trace_analysis import file_hash

PANEL_SHA="4db094c1096a52bc0b937ae9e1a9d2461b8d38b0d57a6eed1247662cab30a7c7"
SCORER_SHA="abf80748dd1fbee701423692e35f1c28c764361c8190f4681e1b9ff47c12ec46"


def members(starts,qualify):
    pilot_seeds={starts[s][r]["seed"] for s,r in PILOT}
    candidates=[(s,r) for s in GOALS for r in range(3)]
    unknown=[h for h in candidates if h[1]>=len(starts[h[0]])]
    reused=[(s,r) for s,r in candidates if (s,r) not in unknown and starts[s][r]["seed"] in pilot_seeds]
    selected=sorted(PILOT) if qualify else [h for h in candidates if h not in reused and h not in unknown]
    return selected,dict(pilot_seeds=sorted(pilot_seeds),unidentified_histories=unknown,
                         all_histories_with_pilot_seed=reused,selected=selected,
                         retained_seeds=sorted({starts[s][r]["seed"] for s,r in selected}))


def analyze(base,module_path,audit_path,atlas_path,qualify):
    if file_hash(module_path)!=PANEL_SHA:
        raise ValueError("Frozen physical panel reducer changed")
    spec=importlib.util.spec_from_file_location("pinned_physical_panel",module_path)
    physical=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(physical)
    if file_hash(physical.SCORER_FILE)!=SCORER_SHA:
        raise ValueError("Frozen physical lookup, packet reader or paired scorer changed")
    score=physical.score
    root=base/TABLE
    sealed=root/"starts"
    seal=score.file_hash(sealed/"receipt.json")
    release=score.file_hash(root/"files.sha256")
    score.verify_packet(sealed,[release],"starts.pt")
    info=score.read(audit_path)
    if (release!="178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576"
            or file_hash(root/"policy.npz")!=WEIGHTS["table"] or score.read(root/"report.json")["checkpoint_sha256"]!=CHECKPOINT
            or not info["all_recorded_checks_passed"] or info["artifacts"]["checkpoint"]["sha256"]!=CHECKPOINT
            or info["artifacts"]["source_config"]["sha256"]!=CONFIG):
        raise ValueError("Table and atlas donor identities differ")
    atlas=score.Atlas(score.load_field(audit_path,atlas_path,16))
    distances=score.FootprintDistances(atlas)
    starts=torch.load(sealed/"starts.pt",weights_only=True,map_location="cpu")["fresh"]
    histories,record=members(starts,qualify)
    results={}
    receipt_hash=hashlib.sha256()
    initial={}
    for policy in POLICIES["table"]:
        paths={}
        for s,r in histories:
            commands={}
            for g in GOALS:
                row,receipt=score.read_command(root,[seal,WEIGHTS["table"]],("fresh",s,r,policy,g))
                receipt_hash.update(receipt.encode())
                dg=known_start(row,starts[s][r])
                if initial.setdefault((s,r),dg)!=dg:
                    raise ValueError("Initial processed DG differs across policies or commands")
                commands[g]=score.compact_path(row,atlas,distances)
            paths[s,r]=commands
        results[policy]=physical.panel_result(histories,paths)
    return dict(schema="intrmotiv/seed-disjoint-table-physical/v1",panel="pilot_check" if qualify else "pilot_seed_disjoint",
                selection=record,packets=len(histories)*16*3,donor_sha256=CHECKPOINT,table_sha256=WEIGHTS["table"],
                starts_receipt_sha256=seal,packet_receipt_sha256=receipt_hash.hexdigest(),atlas_sha256=file_hash(atlas_path),
                panel_scorer_sha256=PANEL_SHA,table_scorer_sha256=SCORER_SHA,results=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("base","module","audit","atlas","output"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--pilot-check",action="store_true")
    args=p.parse_args()
    result=analyze(args.base,args.module,args.audit,args.atlas,args.pilot_check)
    tmp=args.output.with_suffix(".tmp")
    with tmp.open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")
    if args.output.exists():
        raise FileExistsError(args.output)
    os.rename(tmp,args.output)

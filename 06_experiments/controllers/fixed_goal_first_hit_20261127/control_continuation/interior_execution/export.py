"""Verify all four perturbations and attach the canonical independent field scores."""
from pathlib import Path
import sys
import subprocess
import numpy as np
from hpc_runs.first_hit_control.physical_crossings import Atlas, pack_path
from hpc_runs.first_hit_control.trace_analysis import load_field
from collect import digest, read

def original_tapes(base):
    training=base/"landmark_evidence_20261201_r1"
    readout=read(base/"sensory_readout_20261201_r1/models.json")
    hashes=[digest(training/"tapes"/f"{b}_{t}"/"tape.npz") for b in range(32,48) for t in range(4)]
    if hashes!=readout["tapes"]:raise ValueError("Calibration changed")
    return hashes


def collect(folder, *, policy_hashes=None, actions=(3,4)):
    base=folder.parent
    signature=digest(folder/"release.sha256")
    old=base/"independent_planner_64_20261130_r1"
    original = policy_hashes is None
    if original:
        hashes = original_tapes(base)
        policy_hashes = dict(history=hashes, sensory=hashes)
    audit=base/"full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_file=Path(read(audit)["artifacts"]["common_panel_fields"]["path"])
    atlas=Atlas(load_field(audit,atlas_file,16))
    rows=[]
    for b in (34,42):
        start=digest(old/f"block_{b:02}"/"starts/receipt.json")
        for a in actions:
            poses=set()
            for policy, hashes in policy_hashes.items():
                for g in range(16):
                    folder_row=folder/"results"/f"{b}_{a}_{policy}_{g}"
                    seal=read(folder_row/"receipt.json")
                    names=("compact.json","trajectory.json")
                    if (seal["binding"]!=[signature,start,hashes,b,a,policy,g] or
                        seal["files"]!={n:digest(folder_row/n) for n in names}):
                        raise ValueError("Changed evaluation packet")
                    row=read(folder_row/"compact.json")
                    path=read(folder_row/"trajectory.json")
                    if (not path["exact_start_verified"] or (original and row["source"]!=16) or
                        row["source"] != next(iter(path["trajectory"][0]["winner"]),16) or
                        path["source"] != row["source"] or path["command"] != g or
                        (row["block"],row["action"],row["policy"],row["command"])!=(b,a,policy,g)):
                        raise ValueError("Invalid perturbation or command")
                    poses.add((tuple(row["pose"]),tuple(row["rotation"]),row["origin"]))
                    fields=pack_path(path,atlas)
                    winners=[x["winner"][0] if x["winner"] else 16 for x in path["trajectory"]]
                    row.update(mapped_entry=min(fields["visits"][g].values(),default=None),
                               unknown=fields["unmapped"]+fields["outside"],steps=len(path["executed_actions"]),
                               distinct=len(set(winners)-{16}),edges=sorted({(w,v) for w,v in zip(winners,winners[1:]) if w!=v}))
                    rows.append(row)
            if len(poses)!=1:raise ValueError("Expected matched pose across both complete panels")
    ids=[read(f)["job"] for f in (folder/"jobs").glob("*.json")]
    jobs=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(ids),"-o","JobIDRaw,State,ExitCode,Elapsed"],text=True).splitlines()
    if set(x.split("|")[0] for x in jobs)!=set(ids) or any(x.split("|")[1:3]!=["COMPLETED","0:0"] for x in jobs):
        raise ValueError("Incomplete scheduler accounting")
    return dict(records=rows,release=signature,atlas_sha256=digest(atlas_file),tapes=(hashes if original else policy_hashes),accounting=jobs)

if __name__=="__main__":
    import json
    print(json.dumps(collect(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd()),allow_nan=False,separators=(",",":")))

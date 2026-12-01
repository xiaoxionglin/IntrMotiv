"""Combine certified identical old paths and fresh native replays of changed routes."""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from hpc_runs.first_hit_control.physical_crossings import Atlas, pack_path
from hpc_runs.first_hit_control.trace_analysis import load_field
from collect import digest, read
from familiar import evaluate


def run(root):
    base = root.parent
    old = base / "anchor_routes_20261201_r1"
    plan = evaluate(base)
    if json.loads(gzip.decompress((root/"familiar.json.gz").read_bytes())) != json.loads(json.dumps(plan)):
        raise ValueError("Frozen plan differs from the original calibration tapes")
    predicted = {(r["block"],r["goal"]): r for r in plan["records"]}
    audit = base/"full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_file = Path(read(audit)["artifacts"]["common_panel_fields"]["path"])
    atlas = Atlas(load_field(audit, atlas_file, 16))
    rows = []
    for block in range(48,64):
        start = digest(base/f"independent_planner_64_20261130_r1/block_{block:02}/starts/receipt.json")
        with np.load(old/"anchors"/str(block)/"tapes.npz") as bank:
            for goal in range(16):
                p = predicted.get((block,goal))
                if (p is None) != (goal == int(bank["source"])):
                    raise ValueError("Missing or initially satisfied request")
                changed = p is not None and p["shortest"][2] != p["ordered"][2]
                source_root, policy = (root, "ordered") if changed else (old, "select")
                folder = source_root/"results"/f"{block}_{policy}_{goal}"
                seal = read(folder/"receipt.json")
                expected = [digest(source_root/"release.sha256"), start, block, plan["tapes"], policy, goal]
                if seal != dict(binding=expected, files={f:digest(folder/f) for f in ("compact.json","trajectory.json")}):
                    raise ValueError("Native packet binding differs")
                row, path = read(folder/"compact.json"), read(folder/"trajectory.json")
                if (not path["exact_start_verified"] or row["source"]!=int(bank["source"]) or
                        (row["block"],row["policy"],row["command"])!=(block,policy,goal)):
                    raise ValueError("Start or issued command differs")
                w = [s["winner"][0] if s["winner"] else 16 for s in path["trajectory"]]
                if p is None:
                    if row["elapsed"] or row["times"][goal]!=0:
                        raise ValueError("Invalid initial goal")
                else:
                    _, length, tape = p["ordered"]
                    if (path["executed_actions"] != bank[f"a{tape}"][:length].tolist() or
                            w[1:] != bank[f"w{tape}"][:length].tolist() or row["times"][goal] != length):
                        raise ValueError("Actual path differed from selected action and winner sequence")
                field = pack_path(path,atlas)
                row.update(policy="ordered_familiar", fresh=changed, prefix_verified=True,
                           mapped_entry=min(field["visits"][goal].values(),default=None),
                           unknown=field["unmapped"]+field["outside"], distinct=len(set(w)-{16}),
                           edges=sorted({(a,b) for a,b in zip(w,w[1:]) if a!=b}))
                rows.append(row)
    ids=[read(f)["job"] for f in (root/"jobs").glob("*.json")]
    jobs=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(ids),"-o","JobIDRaw,State,ExitCode,Elapsed"],text=True).splitlines()
    if set(x.split("|")[0] for x in jobs)!=set(ids) or any(x.split("|")[1:3]!=["COMPLETED","0:0"] for x in jobs):
        raise ValueError("Incomplete scheduler accounting")
    return dict(records=rows,release=digest(root/"release.sha256"),original=plan["hash"],
                tapes=plan["tapes"],atlas_sha256=digest(atlas_file),accounting=jobs)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),separators=(",",":"),allow_nan=False))

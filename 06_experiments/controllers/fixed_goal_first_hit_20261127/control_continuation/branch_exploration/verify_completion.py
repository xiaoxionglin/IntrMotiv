"""Verify every issued command against the merged bank and its actual native trajectory."""
from pathlib import Path
import gzip
import json
import subprocess
import sys
import numpy as np
from hpc_runs.first_hit_control.physical_crossings import Atlas, pack_path
from hpc_runs.first_hit_control.trace_analysis import load_field
from collect import digest, read
import completion
from coverage_audit import audit


def run(root):
    base = root.parent
    original = base/"branch_exploration_20261201_r1"
    completion.HERE = root
    completion.BASE = original
    witness = audit(original)
    if witness != completion.coverage():
        raise ValueError("Completion plan does not match the two certified banks")
    base_packet = json.loads(gzip.decompress((base/"branch_verify_20261201_r1/outcomes.complete.json.gz").read_bytes()))
    lookup = {(r["block"],r["action"],r["policy"],r["command"]):r for r in base_packet["records"]}
    if len(lookup)!=480 or base_packet["release"]!=digest(original/"release.sha256"):
        raise ValueError("Incomplete primary evaluation")
    bank, hashes = completion.prepared(root,"complete",34,0)
    field_audit = base/"full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_file = Path(read(field_audit)["artifacts"]["common_panel_fields"]["path"])
    atlas = Atlas(load_field(field_audit,atlas_file,16))
    if digest(atlas_file)!=base_packet["atlas_sha256"]:
        raise ValueError("Field atlas changed")
    rows=[]
    for entry in witness:
        block, action, source = entry["block"],entry["action"],entry["source"]
        key, = [k for k in bank if k[1:]==(action,bytes.fromhex(entry["origin"]))]
        anchor = bank[key]
        start=digest(base/f"independent_planner_64_20261130_r1/block_{block:02}/starts/receipt.json")
        for goal in range(16):
            selected = next((mode for mode in ("balanced","uniform") if goal not in entry["missing"][mode]),"complete")
            fresh = selected=="complete"
            folder_root = root if fresh else original
            trial = folder_root/"results"/f"{block}_{action}_{selected}_{goal}"
            receipt = read(trial/"receipt.json")
            binding = [digest(folder_root/"release.sha256"), start, hashes if fresh else base_packet["tapes"][selected],
                       block,action,selected,goal]
            if receipt!=dict(binding=binding,files={n:digest(trial/n) for n in ("compact.json","trajectory.json")}):
                raise ValueError("Trial receipt differs from selected policy")
            row,path=read(trial/"compact.json"),read(trial/"trajectory.json")
            comparator=lookup[block,action,"balanced",goal]
            if (not path["exact_start_verified"] or row["source"]!=source or
                    (row["block"],row["action"],row["policy"],row["command"])!=(block,action,selected,goal) or
                    any(row[k]!=comparator[k] for k in ("seed","pose","rotation","origin"))):
                raise ValueError("Not the same grounded approach")
            winners = [v["winner"][0] if v["winner"] else 16 for v in path["trajectory"]]
            steps = row["elapsed"]
            route = anchor.routes.get(goal,anchor.blind)
            if (path["executed_actions"]!=route.actions[:steps].tolist() or winners[1:]!=route.winners[:steps].tolist()
                    or bool(row["times"][goal] is not None)!=(goal==source or goal in anchor.routes)):
                raise ValueError("Expanded lookup differs from native action or winner prefix")
            fields=pack_path(path,atlas)
            row.update(policy="complete",selected_bank=selected,prefix_verified=True,
                       route_supported=goal in anchor.routes,mapped_entry=min(fields["visits"][goal].values(),default=None),
                       unknown=fields["unmapped"]+fields["outside"], distinct=len(set(winners)-{16}),
                       edges=sorted({(a,b) for a,b in zip(winners,winners[1:]) if a!=b}))
            rows.append(row)
    samples,_=completion.supplements(False)
    jobs=[read(f)["job"] for f in (root/"jobs").glob("*.json")]
    status=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(jobs),"-o","JobIDRaw,State,ExitCode,Elapsed"],text=True).splitlines()
    if set(x.split("|")[0] for x in status)!=set(jobs) or any(x.split("|")[1:3]!=["COMPLETED","0:0"] for x in status):
        raise ValueError("Incomplete supplemental native accounting")
    return dict(records=rows,release=digest(root/"release.sha256"),atlas_sha256=digest(atlas_file),
                tapes=hashes,additional_lengths=[len(p["actions"]) for p in samples],accounting=status)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,separators=(",",":")))

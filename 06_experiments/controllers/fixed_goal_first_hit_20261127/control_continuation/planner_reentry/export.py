"""Combine certified absorbed paths with actually executed changed continuations."""
import gzip
import json
from pathlib import Path
import subprocess

from collect import digest, read
from hpc_runs.first_hit_control.physical_crossings import Atlas, pack_path
from hpc_runs.first_hit_control.trace_analysis import load_field

HERE = Path(__file__).resolve().parent
OLD = HERE.parent/"directed_recall_20261201_r1"


def packet(root, mode, block, goal, release, start):
    folder = root/mode/"results"/f"{block}_route_{goal}"
    seal = read(folder/"receipt.json")
    files = {name: digest(folder/name) for name in ("trajectory.json","compact.json")}
    if seal != dict(binding=[release,start,block,"route",goal],files=files):
        raise ValueError(f"Native packet mismatch at {folder}")
    compact = read(folder/"compact.json")
    path = read(folder/"trajectory.json")
    if (compact["block"],compact["command"],compact["policy"]) != (block,goal,"route") or not path["exact_start_verified"]:
        raise ValueError("Unmatched path")
    return compact,path


def prefix(path, horizon):
    # The action at observation 128 belongs to the changed continuation.
    evidence = [{k:v for k,v in x.items() if k != "action"} for x in path["trajectory"][:horizon+1]]
    return path["executed_actions"][:horizon],evidence


def run():
    base = HERE.parent
    data = json.loads(gzip.decompress((HERE/"baseline.json.gz").read_bytes()))
    baseline = {(x["block"], x["policy"], x["command"]):x for x in data["records"]}
    old_release = digest(OLD/"release.sha256")
    new_release = digest(HERE/"release.sha256")
    if old_release != data["release"] or len(baseline) != 512:
        raise ValueError("Unexpected baseline")
    audit = base/"full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_file = Path(read(audit)["artifacts"]["common_panel_fields"]["path"])
    atlas = Atlas(load_field(audit, atlas_file, 16))
    if digest(atlas_file) != data["atlas_sha256"]:
        raise ValueError("Independent atlas changed")
    result = []
    for b in range(16, 32):
        start = digest(base/f"independent_planner_64_20261130_r1/block_{b:02}/starts/receipt.json")
        for mode in ("aware","blind"):
            paths = []
            for g in range(16):
                old, path = packet(OLD,mode,b,g,old_release,start)
                prior = baseline[b,f"directed_{mode}",g]
                if any(old[k] != prior[k] for k in ("elapsed","times","censored","issued","source","seed")):
                    raise ValueError("Archived path disagrees with score packet")
                repeated = old["elapsed"] > 128
                row = dict(prior)
                if repeated:
                    actual, new_path = packet(HERE,mode,b,g,new_release,start)
                    if prefix(path,128) != prefix(new_path,128):
                        raise ValueError(f"Divergence before assigned handoff: {b} {mode} {g}")
                    path = new_path
                    row.update(actual)
                    fields = pack_path(path,atlas)
                    winners = [x["winner"][0] if x["winner"] else 16 for x in path["trajectory"]]
                    row.update(mapped_entry=min(fields["visits"][g].values(),default=None),
                               unknown=fields["unmapped"]+fields["outside"],steps=len(path["executed_actions"]),
                               distinct=len(set(winners)-{16}),edges=sorted({(w,v) for w,v in zip(winners,winners[1:]) if w!=v}))
                elif old["times"][g] is None or old["censored"]:
                    raise ValueError("Reused command did not absorb")
                row.pop("actions",None)
                row.update(policy=f"reentry_{mode}",rerun=repeated)
                result.append(row)
                paths.append(path)
            if mode=="blind":
                longest = max(paths, key=lambda p:p["elapsed"])
                for p in paths:
                    if prefix(p,p["elapsed"]) != prefix(longest,p["elapsed"]):
                        raise ValueError("Blind route depended on command")
    jobs = [read(f)["job"] for f in (HERE/"jobs").glob("*.json")]
    statuses = subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(jobs),"-o","JobIDRaw,State,ExitCode,Elapsed"],text=True).splitlines()
    if ({x.split("|")[0] for x in statuses} != set(jobs) or
        any(x.split("|")[1:3]!=["COMPLETED","0:0"] for x in statuses)):
        raise ValueError("Incomplete accounting")
    return dict(records=result,release=new_release,baseline_sha256=digest(HERE/"baseline.json.gz"),
                atlas_sha256=digest(atlas_file),accounting=statuses)

if __name__=="__main__":
    print(json.dumps(run(),separators=(",",":"),allow_nan=False))

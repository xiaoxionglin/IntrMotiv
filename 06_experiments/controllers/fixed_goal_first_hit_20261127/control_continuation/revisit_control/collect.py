"""Export lightweight checksummed native outcomes, field visits and route measures."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

BLOCKS=(0,5,10,15)
VISUAL_PANELS = {"visualroute": "visual_routes_20261201_r1", "visualfresh": "visual_routes_fresh_20261201_r1"}
CONTEXT_PANELS = {"historyroute": "route_context_20261201_r1", "historyfresh": "route_context_fresh_20261201_r1"}
MEMBERSHIP_PANELS = {"membership": "route_membership_20261201_r1", "membershipfresh": "route_membership_fresh_20261201_r1"}
VISUAL_MODES = ("raw", "rectified", "bypass", "blind")
NAMES={**VISUAL_PANELS, **CONTEXT_PANELS, **MEMBERSHIP_PANELS,"bank":"bank_transfer_20261201_r1","bankfresh":"bank_replication_20261201_r1","failedfresh":"route_failure_replication_20261201_r1",
       "failure":"route_failure_20261201_r1","retry":"revisit_control_20261201_r1","feedback":"feedback_control_20261201_r1","familiar":"familiar_routes_20261201_r1",
       "directed":"directed_recall_20261201_r1","evidence":"sensory_readout_20261201_r1","anchors":"anchor_routes_20261201_r1",
       "competing":"competing_outcomes_20261201_r1","ordered":"ordered_routes_20261201_r1","transfer":"ordered_transfer_20261201_r1"}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def collect(base,group,physical):
    root=base/NAMES[group]
    signature=digest(root/"release.sha256")
    old=base/"independent_planner_64_20261130_r1"
    if physical:
        import numpy as np
        from hpc_runs.first_hit_control.physical_crossings import Atlas,pack_path
        from hpc_runs.first_hit_control.trace_analysis import load_field
        audit=base/"full_analysis_recovery_release_20261130/field_reuse_audit.json"
        atlas_file=Path(read(audit)["artifacts"]["common_panel_fields"]["path"])
        atlas=Atlas(load_field(audit,atlas_file,16))
    route_trials = group in VISUAL_PANELS or group in CONTEXT_PANELS or group in MEMBERSHIP_PANELS or group in ("directed","competing","transfer","failure","bank","bankfresh","failedfresh")
    blocks=range(16,32) if route_trials else BLOCKS
    if group in ("bankfresh", "visualfresh", "historyfresh", "membershipfresh"):blocks=range(48,64)
    if group=="failedfresh":blocks=range(32,48)
    if group=="evidence":blocks=(*range(32,48),48,53,58,63)
    if group=="anchors":blocks=range(48,64)
    extra_modes = {**dict.fromkeys(VISUAL_PANELS, VISUAL_MODES), **dict.fromkeys(CONTEXT_PANELS, ("context", "blind")),
                   **dict.fromkeys(MEMBERSHIP_PANELS, ("member", "blind"))}
    policies = extra_modes[group] if group in extra_modes else dict(bank=("replacement","blind"),bankfresh=("replacement","blind","original"),failedfresh=("repair","ordered","blind"),failure=("repair","observe"),transfer=("ordered","shortest","blind"),ordered=("route",),competing=("hit","signed"),anchors=("select","blind"),evidence=("dense","clipped"),retry=("static","revisit","blind_revisit"),feedback=("filter","route"),
                  familiar=("familiar",),directed=("aware","blind"))[group]
    rows=[]
    tape_hashes=[]
    coverage={}
    anchor_routes={}
    if group=="anchors":
        for b in blocks:
            folder=root/"anchors"/str(b)
            if not (folder/"receipt.json").exists():continue
            rec=read(folder/"receipt.json")
            files={name:digest(folder/name) for name in ("tapes.npz","coverage.json")}
            if rec!=dict(binding=[signature,digest(old/f"block_{b:02}/starts/receipt.json"),b],files=files):
                raise ValueError("Invalid goal-blind anchor bank")
            tape_hashes.append(files["tapes.npz"])
            coverage[b]=read(folder/"coverage.json")
            if physical:
                from routes import Anchor
                with np.load(folder/"tapes.npz") as packet:
                    anchor=Anchor(int(packet["source"]))
                    for i,length in enumerate(packet["lengths"]):
                        if length:anchor.observe(packet[f"a{i}"],packet[f"w{i}"])
                if coverage[b]["missing"]!=anchor.missing:raise ValueError("Coverage receipt differs")
                anchor_routes[b]=anchor
    if group=="familiar":
        for b in (0,5):
            roots=[]
            for t in range(8):
                folder=root/"tapes"/f"{b}_{t}"
                if not (folder/"receipt.json").exists():continue
                rec=read(folder/"receipt.json")
                hashval=digest(folder/"tape.npz")
                if rec!=dict(binding=[signature,digest(old/f"block_{b:02}/starts/receipt.json"),b,t],files={"tape.npz":hashval}):
                    raise ValueError("Invalid calibration packet")
                tape_hashes.append(hashval)
                if physical:
                    with np.load(folder/"tape.npz") as tape:
                        roots.append(dict(winners=np.unique(tape["winners"]).tolist(),actions=len(tape["actions"]),
                                          censored=bool(tape["censored"]),key=bytes(tape["keys"][0]).hex()))
            coverage[b]=roots
    for b in blocks:
        start=digest(old/f"block_{b:02}/starts/receipt.json")
        blind_paths=[]
        for p in policies:
            if group=="evidence" and b<48 and p=="clipped":continue
            for g in range(16):
                if group=="failure" and p=="observe" and (g!=4 or b%16==4):continue
                if group=="retry":
                    folder=root/f"block_{b:02}"/"results"/f"{p}_{g}"
                    expected=[signature,start,"9e25f7c150185670c192aea629daee8b0226944dd69d236af926e86604581db0",b,p,g]
                elif group=="anchors":
                    folder=root/"results"/f"{b}_{p}_{g}"
                    expected=[signature,start,b,tape_hashes,p,g]
                elif group=="evidence":
                    folder=root/"results"/f"{b}_{p}_{g}"
                    expected=[signature,digest(root/"models.json"),start,b,p,g]
                elif group in ("feedback","ordered"):
                    folder=root/"results"/f"{b}_{p}_{g}"
                    expected=[signature,start,b,p,g]
                elif route_trials:
                    folder=root/p/"results"/f"{b}_route_{g}"
                    expected=[signature,start,b,"route",g]
                else:
                    folder=root/"results"/f"{b}_{g}"
                    expected=[signature,start,tape_hashes,b,g]
                if not (folder/"receipt.json").exists():continue
                rec=read(folder/"receipt.json")
                row=read(folder/"compact.json")
                if (rec["binding"]!=expected or digest(folder/"compact.json")!=rec["files"]["compact.json"] or
                    (row["block"],row["policy"],row["command"])!=(b,"route" if route_trials else p,g)):
                    raise ValueError("Compact outcomes or binding differ")
                if route_trials or group=="ordered":row["policy"]=f"{group}_{p}"
                row.pop("actions",None)
                if physical:
                    path=read(folder/"trajectory.json")
                    if digest(folder/"trajectory.json")!=rec["files"]["trajectory.json"] or not path["exact_start_verified"]:
                        raise ValueError("Invalid actual path")
                    if group=="failure" and p=="observe":
                        original=base/NAMES["transfer"]/"ordered/results"/f"{b}_route_{g}"
                        prior=read(original/"receipt.json")
                        if prior["binding"] != [digest(base/NAMES["transfer"]/"release.sha256"),start,b,"route",g]:
                            raise ValueError("Original path binding differs")
                        if digest(original/"trajectory.json")!=prior["files"]["trajectory.json"]:
                            raise ValueError("Original trajectory changed")
                        prior_path=read(original/"trajectory.json")
                        if any(path[k]!=prior_path[k] for k in ("trajectory","executed_actions","elapsed","censored","exact_start_verified")):
                            raise ValueError("Instrumented route differs from the original path")
                        row["baseline_path_verified"]=True
                    fields=pack_path(path,atlas)
                    visits=fields["visits"][g]
                    if p in ("blind","blind_revisit"):
                        blind_paths.append((path["executed_actions"],[(x["position"],x["rotation"],x["dg"]) for x in path["trajectory"]]))
                    winners=[x["winner"][0] if x["winner"] else 16 for x in path["trajectory"]]
                    if group=="anchors":
                        anchor=anchor_routes[b]
                        chosen=anchor.blind if p=="blind" else anchor.routes.get(g,anchor.blind)
                        steps=len(path["executed_actions"])
                        row["prefix_verified"]=bool(steps==0 or (chosen is not None and
                            path["executed_actions"]==chosen.actions[:steps].tolist() and
                            winners[1:]==chosen.winners[:steps].tolist()))
                        row["witness_time"]=len(anchor.routes[g].actions) if g in anchor.routes else None
                    graph=sorted({(a,c) for a,c in zip(winners,winners[1:]) if a!=c})
                    row.update(mapped_entry=min(visits.values(),default=None),unknown=fields["unmapped"]+fields["outside"],
                               steps=len(path["executed_actions"]),distinct=len(set(winners)-{16}),edges=graph)
                rows.append(row)
        if blind_paths:
            longest=max(blind_paths,key=lambda z:len(z[0]))
            if any(actions!=longest[0][:len(actions)] or poses!=longest[1][:len(poses)] for actions,poses in blind_paths):
                raise ValueError("Changing the nominal command altered a blind trajectory")
    result=dict(group=group,release=signature,records=rows,calibration=coverage)
    if group=="evidence":result["calibration"]=read(root/"models.json")
    if physical:
        expected_count=384 if group=="evidence" else len(blocks)*len(policies)*16
        if group=="failure":expected_count=16*16+15
        if len(rows)!=expected_count:raise ValueError("Physical analysis requires every assigned command")
        result["atlas_sha256"]=digest(atlas_file)
        jobs=list((root/"jobs").glob("*.json")) if group!="retry" else list(root.glob("job_*.json"))
        ids=[read(j)["job"] for j in jobs]
        statuses=subprocess.check_output(["sacct","-X","-n","-P","-j",",".join(ids),"-o","JobIDRaw,State,ExitCode,Elapsed"],text=True)
        result["accounting"]=statuses.splitlines()
        if {s.split("|")[0] for s in result["accounting"]}!=set(ids) or any(
                s.split("|")[1:3]!=["COMPLETED","0:0"] for s in result["accounting"]):
            raise ValueError("Incomplete scheduler accounting")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("group",choices=list(NAMES))
    p.add_argument("--physical",action="store_true")
    args=p.parse_args()
    print(json.dumps(collect(args.base,args.group,args.physical),separators=(",",":"),allow_nan=False))

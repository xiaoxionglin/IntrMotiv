"""Measure field entries and matched route changes in native packets, including the 60 diagnostic starts."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
OLD=BASE/"independent_planner_64_20261130_r1"


def packet_digest(score,path):
    rec=score.read(path/"receipt.json")
    if any(score.file_hash(path/name)!=value for name,value in rec["files"].items()):
        raise ValueError(f"Native packet checksum differs in {path}")
    return rec


def matched_path(own, other):
    common=min(own["elapsed"],other["elapsed"])
    def measures(row):
        trace=row["trajectory"][:common+1]
        xy=np.array([v["position"][:2] for v in trace])
        delta=np.linalg.norm(np.diff(xy,axis=0),axis=1)
        return dict(action_counts=np.bincount(row["executed_actions"][:common],minlength=5).tolist(),
                    xy_length=float(delta[delta<=250].sum()),relocations=int((delta>250).sum()),
                    distinct_positive_winners=len({g for v in trace for g in v["winner"]}),
                    stationary_xy_steps=int((delta==0).sum()))
    one,two=(r["executed_actions"][:common] for r in (own,other))
    diff=next((i for i,(l,r) in enumerate(zip(one,two)) if l!=r), None)
    if own["prefix_seed"]!=other["prefix_seed"] or own["prefix_actions"]!=other["prefix_actions"] or any(
        own["trajectory"][0][k]!=other["trajectory"][0][k] for k in ("position","rotation","dg")):
        raise ValueError("Incompatible matched paths")
    return dict(common=common,first_action_divergence=diff,own=measures(own),comparison=measures(other))


def analyze(phase):
    loc=BASE/"action_model_distilled_full_20261130_r1/physical.py"
    spec=importlib.util.spec_from_file_location("frozen_fields",loc)
    fields=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fields)
    score=fields.score
    audit=BASE/"full_analysis_recovery_release_20261130/field_reuse_audit.json"
    atlas_path=Path(score.read(audit)["artifacts"]["common_panel_fields"]["path"])
    atlas=score.Atlas(score.load_field(audit,atlas_path,16))
    items=[]
    for b in range(64 if phase=="old" else 120):
        if phase=="old":
            s=b%16
            if s==4:continue
            base=OLD/f"block_{b:02}"
            bind=[score.file_hash(base/"starts/receipt.json"),score.file_hash(base/"policy.npz")]
            paths={p:score.read_command(base,bind,("fresh",s,0,p,4))[0] for p in ("planned","blind")}
        else:
            base=HERE/f"group_{b//64}"/f"block_{b%64:02}"
            paths={}
            for p in ("planned","blind","single","strict","ties","direct","distilled"):
                folder=base/"results"/f"{p}_4"
                rec=packet_digest(score,folder)
                row=score.read(folder/"compact.json")
                manifest="tie.sha256" if p in ("ties","strict") else "release.sha256"
                expected=[score.file_hash(HERE/manifest),score.file_hash(base/"policy.npz"),b,row["source"],
                          score.file_hash(base/"fresh_start/receipt.json"),p,4]
                if rec["binding"]!=expected:raise ValueError("Unbound DG4 path")
                paths[p]=score.read(folder/"trajectory.json")
        for p,row in paths.items():
            if row is None:
                items.append(dict(block=b,policy=p,issued=False))
                continue
            path=score.pack_path(row,atlas)
            ref="blind" if p=="planned" else "planned"
            visits=path["visits"][4]
            items.append(dict(block=b,policy=p,issued=True,source=row["source"],seed=path["seed"],
                        hit_time=row["hit_time"],entry_time=min(visits.values(),default=None),
                        components=sorted(visits),unknown_samples=path["unmapped"]+path["outside"],
                        first_unknown=int(path["unknown"]),samples=path["samples"],
                        first_action=row["executed_actions"][0],elapsed=row["elapsed"],
                        compared_with=ref,route=matched_path(row,paths[ref])))
    return dict(phase=phase,atlas_sha256=score.file_hash(atlas_path),trials=items)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["old","new"])
    print(json.dumps(analyze(p.parse_args().phase),allow_nan=False))

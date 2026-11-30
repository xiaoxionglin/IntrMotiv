"""Analyze both independent and screened histories from authenticated native command packets."""
import argparse
from itertools import product
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from contract import (BASE, COHORTS, FULL, GOALS, PILOT, TABLE, V2, WEIGHTS, check_gate,
                      digest, imported_pilot, independent_support, panels_for, read, student_root)


def timing(histories,index,goal=None):
    from hpc_runs.first_hit_control.command_metrics import restricted_time
    rows=[index["distilled",s,r,g,g] for s,r in histories for g in GOALS if s!=g and goal in (None,g)]
    low=high=0
    outcomes=dict(hit=0,deadline=0,censored=0,unissued=0)
    for row in rows:
        lower,upper=restricted_time(row,256)
        low+=lower
        high+=upper
        if not row["issued"]:
            outcomes["unissued"]+=1
        elif row["hit"]:
            outcomes["hit"]+=1
        elif row["censored"]:
            outcomes["censored"]+=1
        else:
            outcomes["deadline"]+=1
    return dict(requests=len(rows),outcomes=outcomes,mean_restricted_time_bounds=[low/len(rows),high/len(rows)] if rows else None)


def analyze(cohort):
    gate=check_gate()
    if gate != read(FULL/"gate.json"):
        raise ValueError("Inputs differ from student gate")
    sys.path[:0]=[str(V2),str(TABLE)]
    import metrics_v2 as metrics
    from physical import analyze_student
    history=list(product(GOALS,range(3)))
    options=["blind"]
    optional={}
    for policy in ("one_step","planned"):
        available=sum((TABLE/"packets"/cohort/f"s{s}_r{r}"/policy/str(g)/"receipt.json").is_file()
                      for s,r in history for g in GOALS)
        optional[policy]=dict(available_commands=available,declared=768,in_comparison=available==768)
        if available==768:
            options.append(policy)
    index,seeds,blind=metrics.packets(TABLE,cohort,history,policies=options)
    own={}
    for subset,root in [([h for h in history if imported_pilot(cohort,*h)],PILOT),
                        ([h for h in history if not imported_pilot(cohort,*h)],FULL)]:
        if not subset:
            continue
        with TemporaryDirectory(dir=FULL) as temp:
            view=Path(temp)
            (view/"policy.npz").symlink_to(PILOT/"decoder_and_final_layer.pt")
            (view/"starts").symlink_to(TABLE/"starts")
            (view/"packets").symlink_to(root/"packets")
            new,new_seeds,_=metrics.packets(view,cohort,subset,policies=["distilled"])
        if any(seeds.get(h)!=new_seeds.get(h) for h in subset):
            raise ValueError("Student and control use different histories")
        index.update(new)
        for s,r in subset:
            for g in GOALS:
                directory=student_root(cohort,s,r)/"packets"/cohort/f"s{s}_r{r}"/"distilled"/str(g)
                if digest(directory/"trials.jsonl") != read(directory/"receipt.json")["files"]["trials.jsonl"]:
                    raise ValueError("Student packet changed before field scoring")
                rows=map(json.loads,(directory/"trials.jsonl").read_text().splitlines())
                own[s,r,g]=next(row for row in rows if row["commanded"])
    policies=["distilled",*options]
    reach,order=metrics.classify_routes(index,history,GOALS,policies)
    records={p:metrics.competing_first_records(index,p,GOALS,GOALS,3,256) for p in policies}
    panels=panels_for(cohort,history,seeds)
    results={}
    for name,selected in panels.items():
        result=metrics.cohort_report(selected,index,blind,records,reach,order,policies=policies,seeds=seeds)
        result["complete_blind_zero_first"]=bool(selected) and (
            all(result["blind"].values()) and result["policies"]["blind"]["first_bounds"]==[0.,0.])
        result["student_time"]=timing(selected,index)
        result["student_time_by_goal"]={g:timing(selected,index,g) for g in GOALS}
        results[name]=result
    # Bound physical provenance to the exact planned-table C05 checkpoint and independent archive.
    audit_path=BASE/"full_analysis_recovery_release_20261130/field_reuse_audit.json"
    field_path=Path(read(audit_path)["artifacts"]["common_panel_fields"]["path"])
    physical=analyze_student(own,cohort,panels,audit_path,field_path,read(TABLE/"report.json")["checkpoint_sha256"])
    result=dict(schema="intrmotiv/full-native-distilled-control/v1",cohort=cohort,bindings=gate,
                optional_controls=optional,goal_control=results,physical=physical)
    if cohort=="fresh":
        screened={seeds[h] for h in panels["pilot"]}
        result["independent_support"]=independent_support(panels["seed_disjoint"],seeds,index)
        result["pilot_seeds"]=sorted(screened)
        result["missing_nonpilot_histories"]=[h for h in panels["nonpilot"] if h not in seeds]
        result["nonpilot_histories_sharing_pilot_seeds"]=[h for h in panels["nonpilot"] if seeds.get(h) in screened]
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=COHORTS)
    args=p.parse_args()
    result=analyze(args.cohort)
    dest=FULL/f"full_{args.cohort}.json"
    encoded=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if dest.exists() and dest.read_text()!=encoded:
        raise ValueError("Existing result differs; version its inputs")
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(encoded)
    tmp.replace(dest)

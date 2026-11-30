"""One frozen option per requested identity, calibrated from executed DG events."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from .field_cue_lookup import digest, read_events

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "06_experiments/controllers/fixed_goal_first_hit_20261127"
FOLDER = STUDY / "option_dispatch"
PARTIAL = STUDY / "runtime/partial_native_sources_00_11/results_8963432"
DESIGN_SHA = "6141b496c485c9a5036737710ecb794e2fb21b3ec7d131472011e822568675c2"
GOALS = 16
UNKNOWN = {"unissued", "terminal_unknown"}
ABSENT = {"absent_by_deadline", "absent_before_command_stop"}


@dataclass
class Library:
    starts: list
    # Array axes: start history, option, DG identity
    times: np.ndarray
    outcomes: np.ndarray
    fields: np.ndarray
    horizon: int

    def permute_options(self, permutation):
        return Library(self.starts, self.times[:,permutation], self.outcomes[:,permutation],
                       self.fields[:,permutation], self.horizon)


def native_library(events, policy, sources):
    starts = [(s,r) for s in sources for r in range(3)]
    shape = (len(starts), GOALS, GOALS)
    times = np.full(shape, 257)
    outcomes = np.empty(shape, object)
    fields = np.empty(shape, object)
    for i,(source,rep) in enumerate(starts):
        for option in range(GOALS):
            for goal in range(GOALS):
                e = events[policy,source,rep,option,goal]
                state = e["outcome"]
                if state in ("initial","hit"):
                    times[i,option,goal] = int(e["observed_time"])
                    if (times[i,option,goal]==0)!=(source==goal) or not 0<=times[i,option,goal]<=256:
                        raise ValueError("Invalid observed winner time")
                elif state not in UNKNOWN | ABSENT:
                    raise ValueError(f"Unexpected outcome {state}")
                outcomes[i,option,goal] = state
                fields[i,option,goal] = e["component"] or e["field_status"] or None
    return Library(starts,times,outcomes,fields,256)


def grid_library(folder):
    starts = [(s,0) for s in range(GOALS)]
    times = np.full((GOALS,GOALS,GOALS),17)
    outcomes = np.full(times.shape,"absent_before_command_stop",object)
    paths = {(s,s):[s] for s in range(GOALS)}
    with (folder/"trials.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["route"]=="first_hit":
                paths[int(row["start"]),int(row["goal"])] = json.loads(row["states"])
    if len(paths)!=GOALS**2:
        raise ValueError("Missing grid option paths")
    for (s,o),path in paths.items():
        if len(path)-1==16:
            outcomes[s,o,:]="absent_by_deadline"
        elif path[-1]!=o:
            raise ValueError("Unexpected native option stop")
        for step,g in enumerate(path):
            if times[s,o,g]>16:
                times[s,o,g]=step
                outcomes[s,o,g]="initial" if step==0 else "hit"
    return Library(starts,times,outcomes,np.full(times.shape,None,object),16)


def order_bounds(lib):
    """Binary g-before-c and signed W for each factual option.

    An external stop when g is seen preserves ordering against c. A valid native
    option stop before either member scores zero. Only a genuinely unresolved
    endpoint or unissued path expands the interval.
    """
    t = lib.times
    unknown = np.isin(lib.outcomes,list(UNKNOWN))
    low = (t[:,:,:,None]<t[:,:,None,:]).astype(np.int8)
    unresolved = unknown[:,:,:,None] & unknown[:,:,None,:]
    high = low + unresolved
    signed_low = low - high.swapaxes(2,3)
    return low, high, signed_low


def calibrate(lib, train, signed_low):
    goals = range(lib.times.shape[2])
    table = []
    for g in goals:
        starts = [i for i in train if lib.starts[i][0]!=g]
        if not starts:
            table.append(g)
            continue
        hits = (lib.times[starts,:,g]<=lib.horizon).sum(axis=0)
        # Every observed start has exactly K-2 competitors, so sums preserve
        # rankings exactly, without floating-point ties influencing the lookup.
        score=np.zeros(len(goals),int)
        for i in starts:
            competitors=[c for c in goals if c not in (g,lib.starts[i][0])]
            score += signed_low[i,:,g][:,competitors].sum(axis=1)
        table.append(max((int(o) for o in goals if hits[o]>=hits[g]),
                         key=lambda o:(score[o],hits[o],o==g,-o)))
    return table


def score(lib, assignments, bounds):
    """Each start has one independently fixed table. All noninitial queries enter."""
    low,high,_=bounds
    K=lib.times.shape[-1]
    per_goal=[]
    for g in range(K):
        statuses=Counter(); fields=Counter(); latencies=[]; pairs=fl=fu=0
        restricted_low=restricted_high=0
        for i,table in assignments.items():
            s,_=lib.starts[i]
            if g==s:
                statuses["initial_request_stop"]+=1
                continue
            o=table[g]
            status=lib.outcomes[i,o,g]
            statuses[status]+=1
            if status=="hit":
                latencies.append(int(lib.times[i,o,g]))
                if lib.fields[i,o,g] is not None:
                    fields[str(lib.fields[i,o,g])]+=1
            if status=="hit":
                lo=hi=int(lib.times[i,o,g])
            elif status in UNKNOWN:
                observed=lib.times[i,o][lib.times[i,o]<=lib.horizon]
                lo=min(lib.horizon,1+int(observed.max())) if observed.size else 1
                hi=lib.horizon
            else:
                lo=hi=lib.horizon
            restricted_low+=lo
            restricted_high+=hi
            for c in range(K):
                if c in (s,g): continue
                fl+=int(low[i,o,g,c])-int(high[i,table[c],g,c])
                fu+=int(high[i,o,g,c])-int(low[i,table[c],g,c])
                pairs+=1
        n=len(assignments)-statuses["initial_request_stop"]
        confirmed=statuses["hit"]; unresolved=sum(statuses[k] for k in UNKNOWN)
        per_goal.append(dict(goal=g,declared_noninitial=n,confirmed=confirmed,
            arrival_lower=confirmed/n if n else None,arrival_upper=(confirmed+unresolved)/n if n else None,
            counts=dict(statuses),median_confirmed_decisions=float(np.median(latencies)) if latencies else None,
            restricted_mean_time_lower=restricted_low/n if n else None,
            restricted_mean_time_upper=restricted_high/n if n else None,
            first_winner_field_counts=dict(fields),FIRST_pairs=pairs,FIRST_sum_lower=fl,FIRST_sum_upper=fu,
            FIRST_lower=fl/pairs if pairs else None,FIRST_upper=fu/pairs if pairs else None))
    n=sum(r["declared_noninitial"] for r in per_goal); pairs=sum(r["FIRST_pairs"] for r in per_goal)
    counts=sum((Counter(r["counts"]) for r in per_goal),Counter())
    return dict(declared_noninitial=n,confirmed=counts["hit"],counts=dict(counts),
                arrival_lower=counts["hit"]/n,arrival_upper=(counts["hit"]+sum(counts[k] for k in UNKNOWN))/n,
                FIRST_pairs=pairs,FIRST_lower=sum(r["FIRST_sum_lower"] for r in per_goal)/pairs,
                FIRST_upper=sum(r["FIRST_sum_upper"] for r in per_goal)/pairs,per_goal=per_goal)


def crossvalidate(lib, seed_groups):
    bounds=order_bounds(lib)
    selected={};folds=[]
    for seed in sorted(set(seed_groups)):
        test=[i for i,v in enumerate(seed_groups) if v==seed]
        train=[i for i,v in enumerate(seed_groups) if v!=seed]
        if not train:
            raise ValueError("Empty option calibration fold")
        table=calibrate(lib,train,bounds[2])
        selected.update({i:table for i in test})
        folds.append(dict(held_out_seed_or_site=seed,training_histories=len(train),
                          assessment_histories=[lib.starts[i] for i in test],table=table))
    return dict(folds=folds,direct=score(lib,{i:list(range(GOALS)) for i in selected},bounds),
                calibrated=score(lib,selected,bounds))


def store(path,data):
    with path.open("x") as stream:
        json.dump(data,stream,indent=2,allow_nan=False)
        stream.write("\n")


def run_grid(output):
    runs=[]
    for seed in (8,99,123):
        folder=STUDY/f"projected_grid_r1/seed_{seed}/projected"
        lib=grid_library(folder)
        correct=crossvalidate(lib,list(range(GOALS)))
        reference=json.loads((folder/"summary.json").read_text())
        direct=correct["direct"]
        if (direct["confirmed"]/direct["declared_noninitial"]!=reference["first_hit_success"]
                or not np.isclose(direct["FIRST_lower"],reference["competing_first_contrast"])):
            raise ValueError("Direct projected policy differs from certified grid evaluator")
        p=(np.arange(GOALS)+1)%GOALS
        shifted=crossvalidate(lib.permute_options(p),list(range(GOALS)))
        recovery=sum(f["table"][g]==int((g-1)%GOALS) for f in shifted["folds"] for g in range(GOALS))
        runs.append(dict(seed=seed,grid_trials_sha256=digest(folder/"trials.csv"),
                         direct_comparison_sha256=digest(folder/"summary.json"),
                         cyclic_option_to_native=p.tolist(),correct=correct,cyclic=shifted,
                         exact_inverse_assignments=recovery,declared_assignments=GOALS**2))
    store(output,dict(schema="intrmotiv/grid-option-dispatch/v1",design_sha256=DESIGN_SHA,runs=runs))


def load_partial(cohort):
    folder=PARTIAL/cohort
    report=json.loads((folder/"report.json").read_text())
    cert=json.loads((folder/"first_events_receipt.json").read_text())
    if (digest(folder/"report.json")!=cert["report_sha256"] or
        digest(folder/"first_events.csv.gz")!=cert["sha256"] or report["included_sources"]!=list(range(12))):
        raise ValueError("Partial native library receipt differs")
    return read_events(folder/"first_events.csv.gz"),report,cert


def check_direct(result,folder,policy):
    with (folder/"per_goal.csv").open() as f:
        ref={int(r["goal"]):r for r in csv.DictReader(f) if r["policy"]==policy}
    for row in result["per_goal"]:
        r=ref[row["goal"]]
        for key in ("FIRST_lower","FIRST_upper","FIRST_pairs"):
            if not np.isclose(row[key],float(r[key])): raise ValueError(f"Canonical {key} mismatch")
        if row["confirmed"]!=int(r["hits"]): raise ValueError("Canonical own arrivals differ")


def collected_seeds(lib,report):
    seed_by_key={}
    for receipt in report["input_receipts"]:
        directory=Path(receipt["directory"])
        summary=STUDY/"runtime/stationary_results"/directory.name/"summary.json"
        if digest(summary)!=receipt["summary_sha256"]: raise ValueError("Seed manifest hash mismatch")
        for r in json.loads(summary.read_text())["matched_start_signatures"]:
            key=r["source"],r["repeat"]
            if key in seed_by_key: raise ValueError("Duplicate native start")
            seed_by_key[key]=r["seed"]
    return [seed_by_key[k] for k in lib.starts]


def run_native(output, frozen):
    # Grid direct equality and recovery under synthetic miswiring precede native selection.
    grid_path=FOLDER/"grid.json"
    grid=json.loads(grid_path.read_text())
    if not all(r["cyclic"]["calibrated"]["FIRST_lower"]>r["cyclic"]["direct"]["FIRST_lower"] for r in grid["runs"]):
        raise ValueError("Cyclic positive control did not improve")
    events,report,cert=load_partial("stationary_projected_r1")
    sources=list(range(12)); lib=native_library(events,"first_hit",sources)
    seeds=collected_seeds(lib,report)
    fit=crossvalidate(lib,seeds)
    check_direct(fit["direct"],PARTIAL/"stationary_projected_r1","first_hit")
    table=calibrate(lib,range(len(seeds)),order_bounds(lib)[2])
    controls={}
    events_legacy,_,legacy_cert=load_partial("main_r1")
    for name,policy in (("frozen_PPO","source"),("finite_horizon","first_hit")):
        pool=native_library(events_legacy,policy,sources)
        controls[name]=score(pool,{i:list(range(GOALS)) for i in range(len(pool.starts))},order_bounds(pool))
        check_direct(controls[name],PARTIAL/"main_r1",policy)
    binding=dict(donor_sha256=report["identities"]["source_checkpoint_sha256"],
                 fitted_sha256=report["identities"]["fitted_checkpoint_sha256"],
                 field_archive_sha256=report["field_archive_sha256"])
    store(frozen,dict(schema="intrmotiv/frozen-option-dispatch/v1",frozen_utc=datetime.now(timezone.utc).isoformat(),
         design_sha256=DESIGN_SHA,implementation_sha256=digest(__file__),grid_sha256=digest(grid_path),
         calibration_events_sha256=cert["sha256"],training_sources=sources,assessment_sources=list(range(12,16)),
         training_seeds=sorted(set(seeds)),table=table,**binding))
    store(output,dict(schema="intrmotiv/partial-option-dispatch/v1",frozen_sha256=digest(frozen),
        calibration="leave discovery seed out; exact histories retained per fold",stationary=fit,
        controls=controls,stationary_events_sha256=cert["sha256"],joint_events_sha256=legacy_cert["sha256"]))


def assess_complete(aggregate_path,field_dir,frozen,output):
    """Future all-source canonical exports, evaluating only the four reserved sources."""
    from .aggregate_evaluation import validate_completed_aggregate
    aggregate=json.loads(aggregate_path.read_text())
    validate_completed_aggregate(aggregate)
    field=json.loads((field_dir/"summary.json").read_text())
    table=json.loads(frozen.read_text()); path=field_dir/"first_events.csv"
    identity=aggregate["identities"]
    if (table["schema"]!="intrmotiv/frozen-option-dispatch/v1" or table["design_sha256"]!=DESIGN_SHA
        or table["implementation_sha256"]!=digest(__file__)
        or field["schema"]!="intrmotiv/first-winner-field-arrivals/v1" or digest(path)!=field["events_sha256"]
        or digest(aggregate_path) not in field["input_sha256"].values()
        or table["field_archive_sha256"] not in field["input_sha256"].values()
        or table["donor_sha256"]!=identity["source_checkpoint_sha256"]
        or table["fitted_sha256"]!=identity["fitted_checkpoint_sha256"]
        or table["assessment_sources"]!=list(range(12,16))):
        raise ValueError("Reserved assessment identities or field export differ from frozen calibration")
    events=read_events(path);lib=native_library(events,"first_hit",table["assessment_sources"])
    starts={}
    for receipt in aggregate["input_receipts"]:
        if not set(receipt["source_ids"]).intersection(table["assessment_sources"]):continue
        summary=Path(receipt["directory"])/"summary.json"
        if digest(summary)!=receipt["summary_sha256"]: raise ValueError("Reserved seed manifest hash mismatch")
        for r in json.loads(summary.read_text())["matched_start_signatures"]: starts[r["source"],r["repeat"]]=r["seed"]
    available={starts[k] for k in lib.starts if k in starts}
    if any(k not in starts and np.any(lib.outcomes[i]!="unissued") for i,k in enumerate(lib.starts)):
        raise ValueError("Missing seed for issued history")
    bounds=order_bounds(lib)
    store(output,dict(schema="intrmotiv/prospective-option-dispatch/v1",aggregate_sha256=digest(aggregate_path),
        events_sha256=digest(path),frozen_sha256=digest(frozen),sources=table["assessment_sources"],
        assessment_seeds=sorted(available),shared_training_seeds=sorted(available.intersection(table["training_seeds"])),
        direct=score(lib,{i:list(range(GOALS)) for i in range(len(lib.starts))},bounds),
        calibrated=score(lib,{i:table["table"] for i in range(len(lib.starts))},bounds)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["grid","native","assess"])
    parser.add_argument("--aggregate",type=Path);parser.add_argument("--fields",type=Path)
    parser.add_argument("--output",type=Path);parser.add_argument("--frozen",type=Path,default=FOLDER/"frozen.json")
    args=parser.parse_args()
    if digest(FOLDER/"design.md")!=DESIGN_SHA: raise ValueError("Prospective design changed")
    if args.phase=="grid": run_grid(args.output or FOLDER/"grid.json")
    elif args.phase=="native": run_native(args.output or FOLDER/"partial.json",args.frozen)
    else: assess_complete(args.aggregate,args.fields,args.frozen,args.output)

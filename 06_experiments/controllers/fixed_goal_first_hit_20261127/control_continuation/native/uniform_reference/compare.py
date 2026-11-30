"""Pair each candidate and random request before resampling whole discovery seeds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from extract_commands import POLICIES, STUDENT_HASH, TABLE_HASH
from worker import HORIZON, STARTS_RECEIPT_SHA, digest


PILOT = {(0,0),(8,0)}


def bounds(hit, possible_hit, time_lo, time_hi):
    return np.asarray([hit,possible_hit,time_lo,time_hi],dtype=np.float64)


def differences(candidate, uniform):
    return np.array([candidate[0]-uniform[1],candidate[1]-uniform[0],
                     candidate[2]-uniform[3],candidate[3]-uniform[2]])


def paired_rows(reference, candidate):
    if candidate["schema"]!="intrmotiv/bound-fresh-requests/v1" or (
            candidate["starts_receipt"],candidate["table_sha256"],candidate["student_sha256"]
    ) != (STARTS_RECEIPT_SHA,TABLE_HASH,STUDENT_HASH):
        raise ValueError("Candidate outcome source changed")
    ref = {(int(r["source"]),int(r["repeat"]),int(r["goal"])):r for r in reference}
    if len(ref)!=720:
        raise ValueError("Incomplete confirmed random reference")
    histories = PILOT if candidate["cohort"]=="pilot" else {(s,r) for s in range(16) for r in range(3)}
    found = set()
    result = []
    for r in candidate["rows"]:
        s,rep,g,p = r["source"],r["repeat"],r["goal"],r["policy"]
        key = (s,rep,g,p)
        if key in found or (s,rep) not in histories or g not in range(16) or p not in POLICIES:
            raise ValueError("Unexpected or duplicate native request")
        found.add(key)
        if g == s:
            if r["hit_time"]!=0 or r["elapsed"]!=0:
                raise ValueError("Incorrect initially satisfied command")
            continue
        b = ref[s,rep,g]
        if (r["seed"],r["decision_start"])!=(int(b["seed"]),int(b["start_t"])):
            raise ValueError("Changed matched discovery seed or prefix")
        t, elapsed = r["hit_time"],r["elapsed"]
        if t is not None:
            if elapsed!=t or r["censored"] or not 0<t<=HORIZON:
                raise ValueError("Invalid native hit")
            active = bounds(1,1,t,t)
        elif r["censored"]:
            if not 0<elapsed<=HORIZON:
                raise ValueError("Inconsistent physical boundary")
            active = bounds(0,1,elapsed,HORIZON)
        else:
            if elapsed!=HORIZON:
                raise ValueError("Uncertified timeout")
            active = bounds(0,0,HORIZON,HORIZON)
        random = bounds(b["event"]=="hit",b["event"]!="miss",int(b["restricted_time_lower"]),int(b["restricted_time_upper"]))
        result.append((r["seed"],s,rep,g,p,active,random))
    if len(found)!=len(histories)*16*len(POLICIES):
        raise ValueError("Incomplete paired panel")
    return result


def stats(selected, seeds, draws):
    n = len(selected)
    if not n:
        raise ValueError("Goal has no eligible observations")
    blocks = []
    for seed in seeds:
        rows = [(a,b) for s,_,_,_,_,a,b in selected if s==seed]
        arr = np.stack([np.concatenate((a,b,differences(a,b))) for a,b in rows]).sum(axis=0) if rows else np.zeros(12)
        blocks.append(np.r_[len(rows),arr])
    block = np.stack(blocks)
    mu = block.sum(axis=0)[1:]/n
    by_seed = []
    for seed, row in zip(seeds,block):
        by_seed.append(dict(seed=seed,requests=int(row[0]),sums=row[1:].tolist()))
    ci = [None]*4
    if len(seeds)>1:
        samples=block[draws].sum(axis=1)
        samples=samples[samples[:,0]>0]
        values=samples[:,9:13]/samples[:,:1]
        ci=[float(np.quantile(values[:,k], .025 if k%2==0 else .975)) for k in range(4)]
    return dict(n=n,candidate_confirmed=int(round(n*mu[0])),random_confirmed=int(round(n*mu[4])),
                candidate_unknown=int(round(n*(mu[1]-mu[0]))),random_unknown=int(round(n*(mu[5]-mu[4]))),
                candidate_time_lo=mu[2],candidate_time_hi=mu[3],random_time_lo=mu[6],random_time_hi=mu[7],
                arrival_rate_delta_lo=mu[8],arrival_rate_delta_hi=mu[9],
                time_delta_lo=mu[10],time_delta_hi=mu[11],
                arrival_delta_seed95_lo=ci[0],arrival_delta_seed95_hi=ci[1],
                time_delta_seed95_lo=ci[2],time_delta_seed95_hi=ci[3]), by_seed


def compare(records,pilot_only):
    def pilot(r):
        return (r[1],r[2]) in PILOT
    groups={"two_pilot_histories":[r for r in records if pilot(r)]}
    if not pilot_only:
        groups.update(all=records,pilot_seed_disjoint=[r for r in records if r[0]!=51000],
                      same_pilot_seed=[r for r in records if r[0]==51000])
    output, clusters = [], []
    for group,rows in groups.items():
        seeds = sorted({r[0] for r in rows})
        draws=np.random.default_rng(417).integers(len(seeds),size=(10000,len(seeds)))
        for policy in POLICIES:
            for target in ("all",*range(16)):
                matched=[r for r in rows if r[4]==policy and target in ("all",r[3])]
                row, by_seed=stats(matched,seeds,draws)
                keys=dict(panel=group,policy=policy,goal=target)
                output.append(dict(**keys,seed_count=len(seeds),**row))
                if target=="all":
                    clusters.extend(dict(**keys,**e) for e in by_seed)
    return output, clusters


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("uniform_requests",type=Path)
    p.add_argument("candidate_requests",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    with args.uniform_requests.open() as f:
        records=list(csv.DictReader(f))
    candidate=json.loads(args.candidate_requests.read_text())
    outcomes=paired_rows(records,candidate)
    rows,clusters=compare(outcomes,candidate["cohort"]=="pilot")
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/"comparisons.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    rec=dict(uniform_sha256=digest(args.uniform_requests),candidate_sha256=digest(args.candidate_requests),
             cohort=candidate["cohort"],candidate_trajectories=len(candidate["rows"]),draws=10000,seed=417,
             sign="candidate minus uniform; negative time is faster",units="arrival probabilities and native decisions",
             seed_sums_columns=["candidate_hit_lo","candidate_hit_hi","candidate_time_lo","candidate_time_hi",
                                "random_hit_lo","random_hit_hi","random_time_lo","random_time_hi",
                                "arrival_delta_lo","arrival_delta_hi","time_delta_lo","time_delta_hi"],
             per_seed=clusters)
    (args.out/"comparison_receipt.json").write_text(json.dumps(rec,indent=2)+"\n")


if __name__=="__main__":
    main()

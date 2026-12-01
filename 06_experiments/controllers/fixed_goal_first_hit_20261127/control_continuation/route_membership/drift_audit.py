"""Factual two-action check of sensory continuation mismatch on archived randomized replay."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.extend(str(HERE.parent/p) for p in ("ordered_routes","route_memory"))
import membership
import order
import policy
from hpc_runs.first_hit_control import randomized_action_probe, replay_fit


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def observed_window(data, start, goals=16, horizon=16):
    """Stop before a physical boundary. An unobserved remainder stays unresolved."""
    found = np.zeros(goals,dtype=bool)
    for row in range(start,start+horizon):
        if (row >= len(data["episode_id"]) or data["episode_id"][row]!=data["episode_id"][start]
                or data["physical_done"][row] or not data["successor_valid"][row]):
            return found, False
        winner = data["winner"][row]
        if winner<goals:
            found[winner]=True
    return found, True


def summarize(records, episodes):
    groups=("inside","outside","discrete_unmatched")
    result={}
    clustered={}
    for group in groups:
        rows=[r for r in records if r["group"]==group]
        matches=[r for r in rows if r["old"]==r["actual"]]
        counts=np.array([[sum(r["mismatch"] for r in matches if r["episode"]==ep),
                          sum(r["episode"]==ep for r in matches)] for ep in episodes])
        clustered[group]=counts
        def observed(action):
            factual=[r for r in rows if r[action]==r["actual"]]
            return dict(command_origins=len(factual),distinct_origins=len({r["row"] for r in factual}),
                        hit_by_16=sum(r["hit"] for r in factual),
                        unresolved_by_16=sum(not r["hit"] and not r["complete"] for r in factual))
        result[group]=dict(opportunities=len(rows),distinct_origins=len({r["row"] for r in rows}),
                           scored_command_origins=len(matches),scored_origins=len({r["row"] for r in matches}),
                           scored_episodes=len({r["episode"] for r in matches}),
                           wrong_next_winner=sum(r["mismatch"] for r in matches),
                           requery_changed_action=sum(r["new"]!=r["old"] for r in rows),
                           factual_continuation=dict(commit=observed("old"),requery=observed("new")))
    draws=np.random.default_rng(20261202).integers(len(episodes),size=(10000,len(episodes)))
    rates=[]
    for group in ("outside","inside"):
        counts=clustered[group][draws].sum(1)
        rates.append(np.divide(counts[:,0],counts[:,1],out=np.full(len(draws),np.nan),where=counts[:,1]>0))
    diffs=rates[0]-rates[1]
    valid=np.isfinite(diffs)
    result["outside_minus_inside"]=dict(
        estimand="Difference in mismatch rate per factual command-origin",
        episode_bootstrap_draws=len(draws),defined_draws=int(valid.sum()),random_seed=20261202,
        percentile_95=np.quantile(diffs[valid],[.025,.975]).tolist() if valid.any() else None)
    return result


def audit(replay,bank,fallback):
    report_path=HERE.parent/"randomized_native/report.json"
    manifest=HERE.parent/"ordered_routes/expanded.sha256"
    registered=json.loads(report_path.read_bytes())
    original={name:h for h,name in (r.split() for r in manifest.read_text().splitlines())}
    hashes={p.name:sha(p) for p in (replay/"replay.npz",replay/"metadata.json",bank,fallback)}
    if (hashes["replay.npz"]!=registered["replay_sha256"] or hashes["metadata.json"]!=registered["metadata_sha256"]
            or sha(bank)!=original["library.npz"] or sha(fallback)!=original["corrected.npz"]):
        raise ValueError("Unexpected replay, ordered route bank or fallback")
    with np.load(bank) as lib,np.load(fallback) as fit:
        agent=membership.MembershipRoutes(*(lib[k] for k in ("features","state","action","next_winner","terminal")),16)
        weights=fit["planned_action"]
        active, mean, scale=(lib[k] for k in ("active","center","scale"))
        cuts=slice(int(lib["start"]),int(lib["stop"]))
    with np.load(replay/"replay.npz") as archive:
        data={k:archive[k] for k in ("episode_id","physical_done","action","random_action",
                                     "successor_valid","successor_core_valid")}
        scores=archive["successor_dg"]
        data["winner"]=np.where(scores.max(1)>0,scores.argmax(1),16)
        ep,done,rand,valid=(data[k] for k in ("episode_id","physical_done","random_action","successor_core_valid"))
        _,test=replay_fit.episode_split(ep,1/3,99)
        held=test[rand[test]]
        if (len(held)!=registered["test_rows"] or
                np.unique(ep[held]).tolist()!=registered["test_episodes"]):
            raise ValueError("Randomized holdout differs from original episode split")
        r=held[held+1<len(ep)]
        pairs=r[rand[r+1] & (ep[r+1]==ep[r]) & valid[r] & ~done[r]]
        rows=pairs[valid[pairs+1] & ~done[pairs+1] & data["successor_valid"][pairs+1]]
        # Origin t+1 is the real next pre-action observation on this same uninterrupted tape.
        core=archive["core"]
        before,after=core[rows],core[rows+1]
        del core
        next_core=archive["successor_core"][rows]
        if not np.array_equal(after[:,:cuts.stop],next_core[:,:cuts.stop]):
            raise ValueError("Recorded successor does not reproduce the next physical core")
        def encode(x):
            return (x[:,cuts][:,active]-mean)/scale
        x,y=encode(before),encode(after)
        w,s=randomized_action_probe.state_codes(before,16,71)
        v,t=randomized_action_probe.state_codes(after,16,71)
        if not np.array_equal(v,data["winner"][rows]):
            raise ValueError("First winner differs between recorded transition and next observation")
    records=[]
    for j,row in enumerate(rows):
        hit,complete=observed_window(data,row+1)
        for goal in range(16):
            if w[j]==goal:
                continue
            agent.begin()
            first=agent.choose(x[j],s[j],w[j],goal,256,weights[s[j],goal])
            cursor=agent.cursor
            if (first!=data["action"][row] or cursor is None or cursor>=agent.end
                    or v[j]!=agent.next_winner[cursor-1] or v[j]==goal):
                continue
            group=agent.continuation_status(y[j],t[j])
            old=agent.action[cursor]
            agent.cursor=None
            new=agent.choose(y[j],t[j],v[j],goal,255,weights[t[j],goal])
            records.append(dict(row=int(row),episode=int(ep[row]),goal=goal,group=group,old=int(old),new=new,
                                actual=int(data["action"][row+1]),hit=bool(hit[goal]),complete=complete,
                                mismatch=int(agent.next_winner[cursor]!=data["winner"][row+1])))
    episodes=np.unique(ep[held])
    return dict(
        inputs=dict(**hashes,randomized_report=sha(report_path),ordered_manifest=sha(manifest),
                    membership_py=sha(membership.__file__),order_py=sha(order.__file__),
                    policy_py=sha(policy.__file__),probe_py=sha(randomized_action_probe.__file__),
                    split_py=sha(replay_fit.__file__),audit_py=sha(__file__)),
        cohort=dict(heldout_randomized=len(held),heldout_episode_ids=episodes.tolist(),
                    consecutive_random_actions=len(pairs),observed_nonterminal_pairs=len(rows),
                    eligible_command_origins=len(records),distinct_eligible_origins=len({r["row"] for r in records})),
        definition="First action matches the frozen ordered policy; route continues, first successor winner agrees and goal is still absent. Group is the native membership predicate at the second decision. Score its predicted second winner only when the second randomized action equals the stored continuation. A row is one (episode, decision) shared across eligible commands.",
        factual_readout="Only randomized second actions matching each prescription are scored. A hit within sixteen observed successors includes subsequent collector actions. Physical ends and unobserved remainders without a hit are unresolved. Counts across the two prescriptions can overlap and do not estimate repeated deployment.",
        all=summarize(records,episodes),DG4=summarize([r for r in records if r["goal"]==4],episodes))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("replay",type=Path)
    p.add_argument("bank",type=Path)
    p.add_argument("fallback",type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),indent=2,allow_nan=False))

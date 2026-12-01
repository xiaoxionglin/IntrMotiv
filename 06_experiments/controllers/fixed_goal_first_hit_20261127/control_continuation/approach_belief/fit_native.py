"""Fit the fixed two-context controller on certified C05 reward-free action interventions."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from hpc_runs.first_hit_control.randomized_action_probe import model_tables, state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash
from model import fit, plan, posterior

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from two_action.estimate import effects


def run(replay, output):
    ref=HERE.parent/"randomized_native"
    report=json.loads((ref/"report.json").read_text())
    if file_hash(replay/"replay.npz") != report["replay_sha256"]:
        raise ValueError("Wrong exploration replay")
    goals,actions,expanded=report["layout"]["goals"],report["actions"],report["expanded"]
    width=goals+1
    states=width**2
    switch=1/32
    with np.load(replay/"replay.npz") as data:
        episode, step, action, random = (data[key] for key in ("episode_id","time_in_episode","action","random_action"))
        current,state=state_codes(data["core"],goals,expanded)
        following,nxt=state_codes(data["successor_core"],goals,expanded)
        done=data["physical_done"]
        assert data["successor_valid"].all() and data["successor_core_valid"].all()
    train_all,test=episode_split(episode,1/3,99)
    train=train_all[random[train_all]]
    assert len(train)==report["training_rows"] and np.unique(episode[test]).tolist()==report["test_episodes"]
    model=model_tables(current[train],state[train],action[train],following[train],nxt[train],done[train],
                       goals,actions,history=True,sham=False)
    y=np.where(done,states+following,nxt)
    offset=states+width
    counts=np.zeros((offset+1,actions,states+width))
    strata=np.r_[state[train],states+current[train],np.full(len(train),offset)]
    np.add.at(counts,(strata,np.tile(action[train],3),np.tile(y[train],3)),1)
    counts=counts[model["stratum"]]
    pooled=counts/counts.sum(axis=-1,keepdims=True)
    winners=np.r_[np.arange(states)//width,np.arange(width)]
    q0=plan(np.stack([pooled]*2),winners,goals,switch)[0]
    with np.load(ref/"policy.npz") as original:
        original_actions=original["planned_action"]
        # Numerically tied optimal actions can depend on sparse summation order.
        gap=q0.max(axis=1)-np.take_along_axis(q0,original_actions[:,None,:],axis=1)[:,0]
        if gap.max()>1e-8: raise ValueError("Pooled values disagree with original planner")
    rng=np.random.default_rng(42)
    kernels,fit_info=fit(state[train],action[train],y[train],episode[train],step[train],pooled,
                         rng.uniform(.25,.75,len(train)),switch)
    q=plan(kernels,winners,goals,switch)
    arrivals=np.eye(width)[winners]
    next_winner=kernels@arrivals
    belief=np.full(2,.5)
    predictions=[]
    for i in test:
        if step[i]==0: belief=np.full(2,.5)
        if random[i]:
            predictions.append(belief.copy())
        belief=posterior(belief,kernels[:,state[i],action[i],y[i]],switch)
    held=test[random[test]]
    beliefs=np.asarray(predictions)
    blocks,inverse=np.unique(episode[held],return_inverse=True)
    draws=np.random.default_rng(311).integers(len(blocks),size=(2000,len(blocks)))
    eligible=current[held,None] != np.arange(goals)
    event=(following[held,None] == np.arange(goals)) & eligible
    def score(choices):
        match=(choices==action[held,None]) & eligible
        own=actions*match*event
        rival=actions*(match.sum(axis=1,keepdims=True)-match)*event/(eligible.sum(axis=1,keepdims=True)-1)
        return (own,rival)
    choices=np.einsum("nk,knag->nag",beliefs,q[:,state[held]]).argmax(axis=1)
    arms=score(choices)
    baseline=score(original_actions[state[held]])
    def estimate(arms):
        return effects(arms,eligible,episode[held],draws)
    prob=np.einsum("nk,knc->nc",beliefs,next_winner[:,state[held],action[held]])
    base_prob=(pooled@arrivals)[state[held],action[held]]
    target=np.eye(width)[following[held]]
    output.mkdir(exist_ok=True,parents=True)
    weights=output/"filter.npz"
    np.savez_compressed(weights,kernels=kernels.astype(np.float32),q=q,pooled_q=q0,switch=switch)
    record=dict(replay_sha256=report["replay_sha256"],checkpoint=report["checkpoint_sha256"],weights=file_hash(weights),
                fit=fit_info,train=len(train),test=len(held),requests=int(eligible.sum()),switch=switch,
                posterior_quantiles=np.quantile(beliefs[:,0],[.1,.5,.9]).tolist(),pooled_equivalence=float(gap.max()),
                brier=dict(pooled=float(np.square(base_prob-target).sum(1).mean()),
                           filtered=float(np.square(prob-target).sum(1).mean())),
                effects=dict(filter=estimate(arms),pooled=estimate(baseline),
                             paired=estimate(tuple(a-b for a,b in zip(arms,baseline)))))
    (output/"fit.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    print(record["fit"],record["brier"],record["effects"]["paired"]["delta"],record["effects"]["paired"]["interval"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("replay",type=Path)
    p.add_argument("out",type=Path)
    opts=p.parse_args()
    run(opts.replay,opts.out)

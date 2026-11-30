"""Fit only on whole training episodes, freeze the direct actor, then evaluate two held-out decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import HERE, first_hit_weights, train
from planner_distillation.fit import predict
from behavior_propensity.evaluate import mixture_terms
from two_action.estimate import effects, paired_terms, support
from hpc_runs.first_hit_control.neural import state_digest
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.stationary_replay_cli import construct_stationary
from hpc_runs.first_hit_control.support_analysis import certified_layout, file_hash


def read(path):
    return json.loads(path.read_text())


def comparisons(terms, eps, row_action, policies, mu):
    result={}
    draws=np.random.default_rng(311).integers(len(np.unique(eps)),size=(2000,len(np.unique(eps))))
    fresh=terms["future_hit"]
    for name,t in terms.items():
        elig=t["eligible"]
        policy=policies[name]
        row=dict(requests=int(elig.sum()),pairs=t["pairs"],per_goal_requests=elig.sum(axis=0).tolist(),
                 one_step_support=support((policy==row_action[:,None])*elig/mu[:,None],eps),
                 second_unresolved_support=support(t["own_support"],eps),
                 new_second_own_winning_origins=(t["incremental"][0]>0).sum(axis=0).tolist())
        for k in ("first","incremental","cumulative","second_choice_given_first_target"):
            row[k]=effects(t[k],elig,eps,draws)
            if name!="future_hit":
                row[k]["future_hit_minus_comparator"]=effects(
                    tuple(x-y for x,y in zip(fresh[k],t[k])),elig,eps,draws)
        result[name]=row
    return result


def run(replay,runtime,grid,out):
    grid_result=read(grid)
    if set(grid_result["seeds"])!={"8","99","123"} or grid_result["design_sha256"]!=file_hash(HERE/"design.md"):
        raise ValueError("Require the completed grid with the amended prospective design")
    prop_dir=HERE.parent/"behavior_propensity/fit"
    prop=read(prop_dir/"report.json")
    original=HERE.parent/"planner_distillation/fit"
    fitted=read(original/"native.json")
    info=read(HERE.parent/"randomized_native/report.json")
    for name,sha in fitted["inputs"].items():
        if file_hash(replay/name)!=sha:
            raise ValueError(f"Changed replay or donor snapshot: {name}")
    for name,sha in fitted["runtime_sha256"].items():
        if file_hash(runtime/name)!=sha:
            raise ValueError(f"Changed runtime arithmetic: {name}")
    meta=read(replay/"metadata.json")
    layout,expanded,actions=certified_layout(meta)
    probabilities=prop_dir/"heldout_probabilities.npz"
    table=HERE.parent/"randomized_native/policy.npz"
    student=original/"decoder_and_final_layer.pt"
    if (file_hash(probabilities)!=prop["probabilities_sha256"] or file_hash(table)!=prop["planner_sha256"]
            or file_hash(student)!=prop["student_sha256"] or meta["random_action_probability"]!=.2):
        raise ValueError("Frozen comparison or action probabilities differ")
    data=np.load(replay/"replay.npz")
    eps,flag,done,valid=data["episode_id"],data["random_action"],data["physical_done"],data["successor_valid"]
    tr,te=episode_split(eps,1/3,99)
    # Build weights on separate copies of the training episode stream; no held-out outcome is visible.
    train_origins=np.flatnonzero(flag[tr])
    origins=tr[train_origins]
    if (len(origins)!=info["training_rows"] or np.unique(eps[tr]).tolist()!=info["training_episodes"]
            or np.unique(eps[te]).tolist()!=info["test_episodes"] or set(eps[tr])&set(eps[te])):
        raise ValueError("Different experiment split")
    core=data["core"]
    current,state=state_codes(core,layout.goals,expanded)
    x=torch.from_numpy(core[origins])
    labels=data["successor_dg"][tr]
    winners=np.where(labels.max(axis=1)>0,labels.argmax(axis=1),layout.goals)
    weights,window_counts=first_hit_weights(train_origins,current[tr],winners,eps[tr],done[tr],
                                           np.zeros(len(tr),bool),valid[tr],layout.goals)
    source=torch.load(replay/"decoder_state.pt",weights_only=True,map_location="cpu")
    torch.manual_seed(99)
    model=construct_stationary(dict(source,eligibility=meta["eligibility"],fit_config={"horizon":1},gamma=.99),runtime)
    model.decoder.load_state_dict(source["decoder_state_dict"],strict=True)
    model.action_parameterization.load_state_dict(source["action_head_state_dict"],strict=True)
    initial=state_digest(model)
    model,updates=train(model,x,data["action"][origins],weights,99)
    out.mkdir(parents=True,exist_ok=True)
    path=out/"future_hit_actor.pt"
    torch.save(model.state_dict(),path)
    weight_sha=file_hash(path)
    # From here onward both student networks and the categorical controller are frozen.
    x=torch.from_numpy(core[te])
    del core
    action=data["action"][te]
    after=data["successor_dg"][te]
    winner=np.where(after.max(axis=1)>0,after.argmax(axis=1),layout.goals)
    live=~done[te]
    nxt=np.arange(len(te))+live.astype(int)
    if (not valid[te].all() or (nxt>=len(te)).any() or not np.array_equal(te[nxt],te+live.astype(int))
            or not np.array_equal(eps[te][nxt],eps[te]) or not np.array_equal(winner[live],current[te[nxt[live]]])):
        raise ValueError("Live successor, held-out identity or physical boundary differs")
    with np.load(probabilities) as f, np.load(table) as t:
        if not np.array_equal(te,f["rows"]):
            raise ValueError("Held-out propensity alignment differs")
        mu=f["mixture"][np.arange(len(te)),action]
        pi={"planner":t["planned_action"][state[te]]}
    pi["future_hit"]=predict(model,x)
    model.load_state_dict(torch.load(student,weights_only=True,map_location="cpu"),strict=True)
    pi["decoder_student"]=predict(model,x)
    terms={name:mixture_terms(current[te],winner,winner[nxt],a,a[nxt],action,action[nxt],live,mu,mu[nxt]) for name,a in pi.items()}
    all_scores=comparisons(terms,eps[te],action,pi,mu)
    for name in ("planner","decoder_student"):
        for k in ("first","cumulative"):
            if not np.isclose(all_scores[name][k]["delta"],prop["policies"][name][k]["delta"],rtol=0,atol=1e-12):
                raise ValueError("Archived comparator effect no longer reproduces")
    uniform=np.flatnonzero(flag[te])
    t=nxt[uniform]
    uniform_terms={name:paired_terms(current[te][uniform],winner[uniform],winner[t],a[uniform],a[t],action[uniform],
                                     action[t],flag[te][t]&live[uniform],live[uniform],actions,.2) for name,a in pi.items()}
    random_scores=comparisons(uniform_terms,eps[te][uniform],action[uniform],{n:a[uniform] for n,a in pi.items()},
                              np.full(len(uniform),1/actions))
    data.close()
    result=dict(inputs=fitted["inputs"],inputs_runtime=fitted["runtime_sha256"],weight_sha256=weight_sha,
                design_sha256=file_hash(HERE/"design.md"),code_sha256=file_hash(__file__),fit_code_sha256=file_hash(HERE/"train.py"),
                grid_sha256=file_hash(grid),propensities_sha256=file_hash(probabilities),
                planner_sha256=prop["planner_sha256"],student_sha256=prop["student_sha256"],
                initial_actor=initial,optimizer_steps=updates,train_episodes=len(np.unique(eps[tr])),
                heldout_episodes=len(np.unique(eps[te])),training=window_counts,all_origins=len(te),
                randomized_origins=len(uniform),physical_terminals=int((~live).sum()),
                all_origin_panel=all_scores,random_override_panel=random_scores)
    (out/"native.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("replay","runtime","grid","output"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    run(a.replay,a.runtime,a.grid,a.output)

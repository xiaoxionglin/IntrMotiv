"""Train the current decoder and motor head on first-hit-weighted factual actions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch

from hpc_runs.first_hit_control.neural import evaluate_readout, state_digest
from hpc_runs.first_hit_control.projected_grid import ENVIRONMENT, SETTINGS, finite_view, fixed_config, load_environment
from hpc_runs.first_hit_control.stationary_readout import StationaryReadout, original_classes, summarize_trials
from hpc_runs.first_hit_control.support_analysis import file_hash

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from action_model_grid.run import GRID_ARCHIVE, SEEDS
from planner_distillation.fit import action_logits


def first_hit_weights(origins, current, following, episode, terminal, cutoff, valid, goals, horizon=16, gamma=.99):
    """Weight each distinct, initially absent target once, after a complete identified outcome window."""
    weights=np.zeros((len(origins),goals),dtype=np.float32)
    status=[]
    for j,i in enumerate(origins):
        reason="horizon"
        for t in range(horizon):
            k=i+t
            if k>=len(following) or episode[k]!=episode[i]:
                reason="cut"
                break
            if not valid[k]:
                reason="unknown"
                break
            target=int(following[k])
            if target>=0 and target<goals and target!=current[i] and weights[j,target]==0:
                weights[j,target]=gamma**t
            if terminal[k]:
                reason="terminal"
                break
            if t+1<horizon and cutoff[k]:
                reason="cut"
                break
        if reason in ("cut","unknown"):
            weights[j]=0
        status.append(reason)
    return weights,dict(origins=len(origins),window_status=dict(Counter(status)),positive_pairs=int((weights>0).sum()),
                        positive_pairs_per_goal=(weights>0).sum(axis=0).tolist(),weight_per_goal=weights.sum(axis=0,dtype=float).tolist(),
                        origins_with_supervision=int((weights.sum(axis=1)>0).sum()))


def train(model,inputs,action,weights,seed):
    model.train()
    factual=torch.as_tensor(action,dtype=torch.long)
    reward=torch.from_numpy(weights)
    # The same fixed denominator is used in every minibatch, including empty individual origins.
    normalizer=float(weights.astype(float).sum()/len(inputs))
    if normalizer<=0:
        raise ValueError("No supervised factual action")
    optimizer=torch.optim.Adam(model.parameters(),lr=.0003)
    rng=np.random.default_rng(seed)
    steps=0
    for _ in range(16):
        order=rng.permutation(len(inputs))
        for start in range(0,len(order),128):
            rows=order[start:start+128]
            logits=action_logits(model,inputs[rows])
            targets=factual[rows,None,None].expand(-1,logits.shape[1],1)
            factual_log_prob=logits.log_softmax(dim=-1).gather(-1,targets).squeeze(-1)
            loss=-(reward[rows]*factual_log_prob).sum()/(len(rows)*normalizer)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            steps+=1
    return model.eval(),steps


def grid():
    config=fixed_config()
    env=finite_view(load_environment(ENVIRONMENT))
    decoder,head,files=original_classes()
    comparison_path=HERE.parent/"planner_distillation/fit/grid.json"
    comparison=json.loads(comparison_path.read_text())
    data={}
    for seed in SEEDS:
        archive=GRID_ARCHIVE/f"reward_free_seed_{seed}.npz"
        saved=json.loads((GRID_ARCHIVE/f"seed_{seed}/projected/summary.json").read_text())
        if file_hash(archive)!=saved["dataset_sha256"] or file_hash(archive)!=comparison["seeds"][str(seed)]["replay"]:
            raise ValueError("Grid replay mismatch")
        with np.load(archive) as d:
            ca3=torch.from_numpy(d["ca3"])
            action=d["action"]
            weights,support=first_hit_weights(np.arange(len(action)),ca3[:,:,0].argmax(dim=1).numpy(),d["successor_dg"].argmax(axis=1),
                                              d["episode_id"],d["terminated"],d["truncated"],np.ones(len(action),bool),16)
        torch.manual_seed(seed)
        model=StationaryReadout(16,config,decoder,head,SETTINGS,action_count=4)
        if state_digest(model)!=saved["initial_parameter_sha256"]:
            raise ValueError("Donor initialization mismatch")
        model,updates=train(model,ca3,action,weights,seed)
        trials=evaluate_readout(model,env,np.eye(16,dtype=np.float32),tuple(range(16)),config,seed)
        summary,first=summarize_trials(trials,env,config)
        own=[r for r in trials if r["route"]=="first_hit" and r["start"]!=r["goal"]]
        if len(own)!=240 or len(first)!=3360:
            raise ValueError("Incomplete grid intervention")
        # Row-major 4x4 GeoMem coordinates give exact shortest Manhattan lengths.
        short=np.asarray([abs(r["start"]//4-r["goal"]//4)+abs(r["start"]%4-r["goal"]%4) for r in own])
        elapsed=np.asarray([r["decisions"] for r in own])
        if np.any(elapsed<short) or not np.isclose(short.mean(),summary["mean_shortest_distance"]):
            raise ValueError("Grid labels do not reproduce canonical shortest distances")
        hits=np.asarray([r["success"] for r in own],bool)
        failed=[dict(start=r["start"],goal=r["goal"],actions=json.loads(r["actions"])) for r in own if not r["success"]]
        data[str(seed)]=dict(donor_sha256=saved["initial_parameter_sha256"],replay_sha256=file_hash(archive),
                             final_weights_digest=state_digest(model),optimizer_steps=updates,support=support,grid=summary,
                             hits=int(hits.sum()),successful_shortest=int((hits&(elapsed==short)).sum()),
                             successful_detours=int((hits&(elapsed>short)).sum()),timeouts=len(failed),
                             capped_latency=float(elapsed.mean()),average_excess_vs_shortest=float((elapsed-short).mean()),
                             goals_reached_from_every_other_start=sum(all(r["success"] for r in own if r["goal"]==g) for g in range(16)),
                             failed_queries=failed)
    return dict(design_sha256=file_hash(HERE/"design.md"),source_sha256=file_hash(__file__),
                original_runtime_sha256={f.name:file_hash(f) for f in files},comparison_sha256=file_hash(comparison_path),
                seeds=data,matched_all_pairs_reference=all(v["hits"]==240 and v["grid"]["competing_first_contrast"]>0 for v in data.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    result=grid()
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

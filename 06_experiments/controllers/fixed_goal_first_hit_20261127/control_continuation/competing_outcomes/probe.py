"""Use randomized first actions to learn and evaluate signed pairwise order returns."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from action_duration.score import cluster_interval, first_times, replay_panel, score_order
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash

HORIZON = 16


def labels(times, current):
    goals = times.shape[1]
    eligible = current[:,None] != np.arange(goals)
    order = np.sign(times[:,None,:].astype(float)-times[:,:,None])
    scores = (order * eligible[:,None,:]).sum(axis=2)/(eligible.sum(axis=1)-1)[:,None]
    return eligible, (times <= HORIZON).astype(float), scores


def toy():
    # The two primitives start tours that reach both goals in opposite orders.
    times = np.array([[1,2], [2,1]])
    _, hit, signed = labels(times,np.full(2,2))
    # In a second environment the choices are to take a forced detour or stall.
    _, forced_hit, forced_signed = labels(np.array([[1,2],[17,17]]),np.full(2,2))
    return dict(tour_hit_choices=hit.argmax(0).tolist(),tour_signed_choices=signed.argmax(0).tolist(),
                detour_hit_choice=int(forced_hit[:,1].argmax()),detour_signed_choice=int(forced_signed[:,1].argmax()))


def fit(detail, current, action, times, actions):
    goals = times.shape[1]
    size = (goals+1)**2
    pooled = size+goals+1
    eligible, hit, signed = labels(times,current)
    codes = np.concatenate((detail,size+current,np.full(len(detail),pooled)))
    index = (codes,np.tile(action,3))
    shape = (pooled+1,actions,goals)
    counts = np.zeros(shape,dtype=int)
    np.add.at(counts,index,np.tile(eligible,(3,1)))
    # Require observations of every action for this specific eligible request.
    complete = counts.min(axis=1)>0
    if not complete[pooled].all():
        raise ValueError("Missing action/goal in pooled randomized data")
    states = np.arange(size)[:,None]
    coarse = size + states//(goals+1)
    target = np.arange(goals)
    group = np.where(complete[states,target],states,np.where(complete[coarse,target],coarse,pooled))
    result = {}
    for kind,values in (("hit",hit),("signed",signed)):
        sums = np.zeros(shape)
        np.add.at(sums,index,np.tile(values*eligible,(3,1)))
        means = sums[group,:,target]/counts[group,:,target]
        result[kind] = means.argmax(axis=-1)
    return result


def estimate(panel, choices):
    current,times,a = (panel[k] for k in ("current","times","factual_action"))
    eligible,own,alternate = score_order(times,current,choices,a,5,HORIZON)
    denom = eligible.sum(1)
    effect = (own-alternate)*eligible
    reaches = 5*(choices==a[:,None])*(times<=HORIZON)*eligible
    def interval(x):
        return [100*v for v in cluster_interval(x.sum(1),denom,panel["blocks"],panel["draws"])]
    return dict(order_pp=100*effect.sum()/denom.sum(), interval=interval(effect),
                arrival_pct=100*reaches.sum()/denom.sum(),arrival_interval=interval(reaches),
                by_goal_order_pp=(100*effect.sum(0)/eligible.sum(0)).tolist()),effect,reaches


def run(replay):
    panel = replay_panel(replay)
    report = json.loads((HERE.parent/"randomized_native/report.json").read_text())
    with np.load(replay/"replay.npz") as data:
        episodes = data["episode_id"]
        train,_ = episode_split(episodes,1/3,99)
        rows = train[data["random_action"][train]]
        # Final episode was cut off partway by the replay collection budget.
        # Earlier complete episodes can terminate naturally inside the window.
        valid_window = (episodes[rows] != episodes[-1]) | (rows+HORIZON<=len(episodes))
        origins = rows[valid_window]
        current,detail = state_codes(data["core"][origins],16,report["expanded"])
        dg = data["successor_dg"]
        winner = np.where(dg.max(1)>0,dg.argmax(1),16)
        times = first_times(origins,winner,data["physical_done"],data["successor_valid"],episodes,16,HORIZON)
        models = fit(detail,current,data["action"][origins],times,5)
    with np.load(HERE.parent/"randomized_native/policy.npz") as table:
        original = table["planned_action"].copy()
        original[:,4] = table["one_step_action"][:,4]
    models["corrected"] = original
    results,effects,arrivals = {},{},{}
    selections = {k:v[panel["detail"]] for k,v in models.items()}
    for k,c in selections.items():
        results[k],effects[k],arrivals[k]=estimate(panel,c)
    eligible = panel["current"][:,None]!=np.arange(16)
    paired = {}
    for k in ("hit","corrected"):
        diff = effects["signed"]-effects[k]
        arr = arrivals["signed"]-arrivals[k]
        def contrast(x):
            return dict(pp=100*x.sum()/eligible.sum(),interval=[100*v for v in cluster_interval(
                x.sum(1),eligible.sum(1),panel["blocks"],panel["draws"])])
        paired[k]=dict(order=contrast(diff),arrival=contrast(arr),
                       action_disagreement=float(((selections["signed"]!=selections[k])*eligible).sum()/eligible.sum()))
    return dict(toy=toy(),replay_sha256=report["replay_sha256"],training_randomized=len(origins),
                incomplete_training_suffix=int((~valid_window).sum()),training_episodes=len(np.unique(episodes[origins])),
                test_origins=len(panel["rows"]),test_episodes=len(panel["heldout"]),eligible=int(eligible.sum()),
                estimates=results,signed_minus=paired),models

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("replay",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    evidence,models=run(args.replay)
    np.savez_compressed(args.output/"actions.npz",hit=models["hit"],signed=models["signed"])
    evidence["action_tables_sha256"]=file_hash(args.output/"actions.npz")
    (args.output/"results.json").write_text(json.dumps(evidence,indent=2,allow_nan=False)+"\n")

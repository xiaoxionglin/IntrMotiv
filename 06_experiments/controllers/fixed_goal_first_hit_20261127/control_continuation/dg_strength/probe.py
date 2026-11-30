"""Fit a single continuous processed-DG covariate over the frozen categorical baseline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from hpc_runs.first_hit_control.geomem_tasks import DEFAULT_GEOMEM, load_source_module
from hpc_runs.first_hit_control.randomized_action_probe import model_tables, state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from previous_motor.previous_motor_probe import brier, evaluate_panel


def read(path):
    return json.loads(path.read_text())


def scaling(group, values, size):
    """Each group uses training-only location, scale and observed support."""
    out=np.zeros((size,4))
    for group_id in np.unique(group):
        x=values[group==group_id]
        out[group_id]=(x.mean(),x.std(),x.min(),x.max())
    return out


def standardized(values, stats):
    mean, std, lower, upper = stats.T
    bounded=np.clip(values,lower,upper)
    return np.divide(bounded-mean,std,out=np.zeros_like(bounded),where=(upper>lower)&(std>0))


def fit_slopes(offset, z, current, action, outcome, winner_count):
    """Penalized multinomial fit; identical slopes govern all trace codes of one winner."""
    actions, categories=offset.shape[1:]
    fitted=np.zeros((winner_count,actions+1,categories))
    info={}
    for w in np.unique(current):
        chosen=current==w
        a, y, x=action[chosen],outcome[chosen],z[chosen,None]
        rows=np.arange(len(y))
        log_offset=np.log(offset[chosen][rows,a])
        def loss(flat):
            beta=flat.reshape(actions+1,categories)
            logits=log_offset + x*(beta[0]+beta[1+a])
            normalizer=logsumexp(logits,axis=1)
            nll=(normalizer-logits[rows,y]).sum()+.5*(beta[0]**2).sum()+2*(beta[1:]**2).sum()
            residual=np.exp(logits-normalizer[:,None])
            residual[rows,y]-=1
            residual*=x
            gradient=np.vstack([beta[0]+residual.sum(axis=0),4*beta[1:]])
            np.add.at(gradient,a+1,residual)
            return nll,gradient.ravel()
        solution=minimize(loss,fitted[w].ravel(),jac=True,method="L-BFGS-B",
                          options=dict(maxiter=500,ftol=1e-13,gtol=1e-8))
        if not solution.success or not np.isfinite(solution.x).all():
            raise ValueError(f"Unconverged slope fit for DG code {w}: {solution.message}")
        fitted[w]=solution.x.reshape(actions+1,categories)
        info[str(w)]=dict(rows=len(y),iterations=int(solution.nit),
                          max_abs_gradient=float(np.abs(solution.jac).max()))
    return fitted,info


def adjusted(base, z, current, fitted):
    beta=fitted[current]
    output=softmax(np.log(base)+z[:,None,None]*(beta[:,:1]+beta[:,1:]),axis=-1)
    # Preserve exact ties and exact equality wherever the predeclared covariate is constant.
    output[z==0]=base[z==0]
    return output


def toy():
    source=DEFAULT_GEOMEM/"geomem-env/src/geomem_env/environment.py"
    if file_hash(source)!=read(HERE.parent/"action_model_grid/results.json")["geomem_sha256"]:
        raise ValueError("GeoMem fork changed")
    geomem=load_source_module(source,"scalar_dg_fork")
    env=geomem.aliased_t_maze(corridor_length=4)
    entries=[]
    for context in range(2):
        state=env.step((),f"C{context}")
        for _ in range(3):
            state=env.step(state,"F")
        if geomem.sensory_alias_key(env,state)!=("corridor",3):
            raise ValueError("Approaches have different junction symbols")
        for a in range(2):
            for t in range(20):
                successor=env.step(state,("L","R")[a^(t<3)])
                entries.append((context,a,int(successor[1]==5)^context))
    ctx,action,event=np.asarray(entries).T
    n=len(ctx)
    base=np.full((n,2,2),.5)
    results={}
    for label,amp in (("constant",np.ones(n)),("informative",1.+ctx)):
        v=np.log1p(amp)
        group=np.zeros(n,int)
        z=standardized(v,scaling(group,v,1)[group])
        fitted,_=fit_slopes(base,z,group,action,event,1)
        full=adjusted(base,z,group,fitted)
        report={}
        for name,p in (("zero_slope",base),("slope",full)):
            policy=p.argmax(axis=1)
            per_goal=(event[:,None]==np.arange(2))
            match=(action[:,None]==policy)
            own=float((2*match*per_goal).mean())
            other=float((2*match[:,::-1]*per_goal).mean())
            report[name]=dict(own=own,alternate=other,selectivity=own-other,
                              action_probabilities_by_context=[p[ctx==c][0].tolist() for c in range(2)],
                              multiclass_brier=float(brier(p[np.arange(n),action],event).mean()))
        results[label]=report
    return results


def compare(left,right,current,action,outcome,episodes,mu):
    # The certified previous-action probe exposes a paired table scorer. Its auxiliary
    # history-label and fallback summaries are specific to that study and unused here.
    n=len(action)
    v=evaluate_panel(left,right,current,np.zeros(n,int),action,outcome,episodes,mu,np.ones(n,bool))
    return dict(origins=v["origins"],episodes=v["episodes"],requests=v["eligible_requests"],
                eligible_per_goal=v["eligible_per_goal"],observed_hits=v["observed_arrivals"],
                changed_actions=v["changed_actions"],changed_per_goal=v["changed_actions_per_goal"],
                brier_first=v["brier"]["base"],brier_second=v["brier"]["previous"],
                brier_gain=v["brier"]["improvement"],pooled_brier_gain=v["brier"]["pooled_improvement"],
                action_contrast_brier_gain=v["brier"]["action_contrast_improvement"],
                steering_first=v["steering"]["base"],steering_second=v["steering"]["previous"],
                steering_gain=v["steering"]["paired_change"],first_support=v["steering"]["base_support"],
                second_support=v["steering"]["previous_support"])


def ranking(scores):
    return [dict(actions=np.flatnonzero(scores==v).tolist(),probability=float(v)) for v in np.unique(scores)[::-1]]


def native(replay):
    fit_dir=HERE.parent/"randomized_native"
    fit=read(fit_dir/"report.json")
    prop_dir=HERE.parent/"behavior_propensity/fit"
    probs=prop_dir/"heldout_probabilities.npz"
    if (file_hash(replay/"replay.npz")!=fit["replay_sha256"] or file_hash(replay/"metadata.json")!=fit["metadata_sha256"]
            or file_hash(fit_dir/"policy.npz")!=fit["policy_sha256"] or file_hash(probs)!=read(prop_dir/"report.json")["probabilities_sha256"]
            or file_hash(Path(sys.modules[model_tables.__module__].__file__))!=fit["source_sha256"]):
        raise ValueError("Inputs differ from frozen C05 readout and certified propensities")
    goals,actions,expanded=fit["layout"]["goals"],fit["actions"],fit["expanded"]
    with np.load(replay/"replay.npz") as d:
        eps,action,flag,done=d["episode_id"],d["action"],d["random_action"],d["physical_done"]
        train_all,test=episode_split(eps,1/3,99)
        train,random=train_all[flag[train_all]],test[flag[test]]
        if (len(train)!=fit["training_rows"] or len(random)!=fit["test_rows"] or np.unique(eps[train]).tolist()!=fit["training_episodes"]
                or np.unique(eps[test]).tolist()!=fit["test_episodes"] or not d["successor_valid"][np.r_[train,test]].all()):
            raise ValueError("Randomization, split or genuine successor availability differs")
        core=d["core"]
        current,state=state_codes(core,goals,expanded)
        amplitude=core[:,:goals*expanded:expanded].max(axis=1).astype(float)
        del core
        if np.min(amplitude)<0 or not np.isfinite(amplitude).all():
            raise ValueError("Unverified nonnegative current DG strength")
        successor,next_state=state_codes(d["successor_core"][train],goals,expanded)
        dg=d["successor_dg"]
        outcome=np.where(dg.max(axis=1)>0,dg.argmax(axis=1),goals)
        if not np.array_equal(successor,outcome[train]) or not d["successor_core_valid"][train].all():
            raise ValueError("Invalid randomized training successors")
    base=model_tables(current[train],state[train],action[train],outcome[train],next_state,done[train],goals,actions,
                      history=True,sham=False)
    old,selected=base["conditional"],base["stratum"]
    with np.load(fit_dir/"policy.npz") as f:
        if not np.array_equal(old[:,:,:goals].argmax(axis=1),f["one_step_action"]):
            raise ValueError("Original one-step actions do not match the frozen artifact")
    size=len(old)
    global_id=size+goals+1
    groups=np.r_[state[train],size+current[train],np.full(len(train),global_id)]
    counts=np.zeros((global_id+1,actions),int)
    np.add.at(counts,(groups,np.tile(action[train],3)),1)
    denom=counts[selected,:,None]
    zero=(np.rint(old*denom)+1/(goals+1))/(denom+1)
    if not np.allclose(zero.sum(axis=-1),1):
        raise ValueError("Offset normalization differs")
    stats=scaling(groups,np.tile(np.log1p(amplitude[train]),3),global_id+1)[selected]
    z=standardized(np.log1p(amplitude),stats[state])
    fitted,details=fit_slopes(zero[state[train]],z[train],current[train],action[train],outcome[train],goals+1)
    with np.load(probs) as f:
        if not np.array_equal(test,f["rows"]):
            raise ValueError("Factual mixture alignment differs")
        mu=f["mixture"][np.arange(len(test)),action[test]]
    panels={}
    for name,rows,prop in (("all_origins",test,mu),("randomized_override",random,np.full(len(random),1/actions))):
        code=state[rows]
        true=adjusted(zero[code],z[rows],current[rows],fitted)
        args=(current[rows],action[rows],outcome[rows],eps[rows],prop)
        panels[name]=dict(genuine_terminals=int(done[rows].sum()),
                          clipped_to_training_range=int(((np.log1p(amplitude[rows])<stats[code,2])
                                                         |(np.log1p(amplitude[rows])>stats[code,3])).sum()),
                          zero_amplitude=int((amplitude[rows]==0).sum()),
                          smoothing_only=compare(old[code],zero[code],*args),
                          slope_versus_zero=compare(zero[code],true,*args),
                          slope_versus_archived=compare(old[code],true,*args))
    branch=HERE.parent/"historical_branches"
    recs=read(branch/"inputs.json")["starts"]
    evidence=branch/"native_result"
    receipt=read(evidence/"receipt.json")
    if any(file_hash(evidence/n)!=sha for n,sha in receipt["files"].items()):
        raise ValueError("Native witness packet changed")
    trials=read(evidence/"results.json")["trials"]
    witness=[]
    with np.load(evidence/"initial_cores.npz") as cores:
        for r in recs:
            key=f"s{r['source']}_r{r['repeat']}"
            core=cores[key]
            cur,st=state_codes(core,goals,expanded)
            amp=float(core[0,:goals*expanded:expanded].max())
            logv=np.log1p([amp])
            zs=standardized(logv,stats[st])
            successful={int(a) for a,t in r["archived"].items() if t["post"]["winner"]==[11]}
            successful.update(t["action"] for t in trials if t["source"]==r["source"] and t["repeat"]==r["repeat"]
                              and t["post"] is not None and t["post"]["winner"]==[11])
            scores={}
            for tag,p in (("archived",old[st]),("zero",zero[st]),("strength",adjusted(zero[st],zs,cur,fitted))):
                a=int(p[0,:,11].argmax())
                scores[tag]=dict(ranking=ranking(p[0,:,11]),action=a,hit=a in successful)
            lo,hi=stats[st[0],2:]
            witness.append(dict(start=key,state=st.item(),strength=amp,standardized_clipped=zs.item(),
                                strength_range=np.expm1([lo,hi]).tolist(),state_training_rows=int(denom[st[0]].sum()),
                                training_by_action=denom[st[0],:,0].tolist(),inside_training_range=bool(lo<=logv[0]<=hi),
                                relative_log_strength=float((logv[0]-lo)/(hi-lo)) if hi>lo else None,
                                successful_actions=sorted(successful),scores=scores))
    return dict(replay_sha256=fit["replay_sha256"],base_policy_sha256=fit["policy_sha256"],propensities_sha256=file_hash(probs),
                historical_receipt_sha256=file_hash(evidence/"receipt.json"),training_rows=len(train),training_episodes=len(np.unique(eps[train])),
                fit_by_winner=details,trained_slopes_sha256=hashlib.sha256(fitted.tobytes()).hexdigest(),witness=witness,panels=panels)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    experiment=dict(protocol_sha256=file_hash(HERE/"design.md"),code_sha256=file_hash(__file__),toy=toy())
    experiment["native"]=native(args.replay)
    args.output.write_text(json.dumps(experiment,indent=2,allow_nan=False)+"\n")

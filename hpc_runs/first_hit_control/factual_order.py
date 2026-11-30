"""Directly fit the existing action head to factual first-encounter ordering."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from .detectors import detector_hits
from .neural import digest, evaluate_readout, state_digest, write_csv
from .projected_grid import (ENVIRONMENT, ROOT, SETTINGS, archived_path,
                             finite_view, fixed_config, load_environment)
from .stationary_readout import StationaryReadout, original_classes, fit_stationary, summarize_trials

STUDY = ROOT / "06_experiments/controllers/fixed_goal_first_hit_20261127"
GRID = STUDY / "projected_grid_r1"
DESIGN = STUDY / "factual_order/design.md"
DESIGN_HASH = "0bbaeafcf1100a31c71e04bb8fd9c2545e0d581112d29061d908b774868dd19a"
GRID_RESULTS_HASH = "edfe2acb6d3a114afe0e2a732026ae695fdce353dbe3eb26415f7f8579de0eaa"


def order_labels(current, successor, episode_id, terminated, truncated, valid, horizon):
    """Return factual signed rank for each eligible goal; incomplete paths are unlabelled.

    Inputs are processed DG winner IDs (-1 = silent), except current is a one-hot
    winner matrix used to declare the complete goal vocabulary. Unknown successor
    preempts even a reported terminal. A valid terminal at lag k is observed.
    """
    n, goals = current.shape
    if horizon < 1 or any(np.asarray(x).shape != (n,) for x in (successor, episode_id, terminated, truncated, valid)):
        raise ValueError("Invalid factual path inputs")
    if (current.sum(1) > 1).any() or (successor < -1).any() or (successor >= goals).any():
        raise ValueError("Require a unique winner/silence for each observation")
    labels = np.zeros((n, goals), dtype=np.float32)
    mask = np.zeros_like(labels, dtype=bool)
    status = []
    for start in range(n):
        times = np.full(goals, horizon + 1)
        for t in range(1, horizon + 1):
            i = start + t - 1
            if i == n or episode_id[i] != episode_id[start]:
                end = "collection_cut"
                break
            if not valid[i]:
                end = "unknown_successor"
                break
            winner = successor[i]
            if winner >= 0:
                times[winner] = min(t, times[winner])
            if terminated[i] or t == horizon:
                end = "certified_terminal" if terminated[i] else "complete_horizon"
                break
            if truncated[i]:
                end = "collection_cut"
                break
        status.append(end)
        eligible = np.flatnonzero(~current[start].astype(bool))
        if end in ("complete_horizon", "certified_terminal") and len(eligible) >= 2:
            ranks = times[eligible]
            # Rows are commanded goals, columns are competitors. Self has sign zero.
            labels[start, eligible] = np.sign(ranks[None, :] - ranks[:, None]).sum(1) / (len(eligible)-1)
            mask[start, eligible] = True
    return labels, mask, {name:status.count(name) for name in sorted(set(status))}


def tiny_branch():
    """Compare regressed labels to exact two-step behavior-continuation expectation."""
    # First action L observes goal1; R observes silence. Uniform second action
    # from L reaches goal2 or silence, and from R reaches goal2 or goal1.
    paths = [(a, first, last) for a, first, lasts in [(0,1,[2,-1]),(1,-1,[2,1])] for last in lasts]
    squared_loss_means = {}
    for a in (0,1):
        samples=[]
        for action, first, last in paths:
            if action != a:
                continue
            current = np.zeros((2,4), bool)
            current[0,0] = True
            if first >= 0: current[1,first] = True
            labels, mask, _ = order_labels(current, np.array([first,last]), np.zeros(2,int),
                np.array([False,False]), np.array([False,True]), np.ones(2,bool),2)
            assert mask[0].tolist() == [False,True,True,True]
            samples.append(labels[0,1:])
        squared_loss_means[str(a)] = np.mean(samples,axis=0).tolist()
    # Direct enumeration: L always sees goal1 first. Goal2 then beats absent
    # goal3 in half of paths, but always loses to goal1. R first sees one of
    # goal1/goal2 equiprobably while goal3 stays absent.
    expected = {"0":[1.,-.25,-.75],"1":[.25,.25,-.5]}
    if squared_loss_means != expected:
        raise AssertionError((squared_loss_means,expected))
    return dict(action_conditional_average_labels=squared_loss_means, independent_exact_expectation=expected)


def signed_identity(paths, source, goals, horizon):
    """Independent W score via which of each two winners appears first."""
    events = []
    for goal, competitor in product(goals,repeat=2):
        if source in (goal,competitor) or goal == competitor:
            continue
        first = next((s for s in paths[goal][1:horizon+1] if s in (goal,competitor)),None)
        events.append(1 if first==goal else (-1 if first==competitor else 0))
    return np.mean(events)


class FactualBatch:
    def __init__(self, labels, mask):
        self.labels = torch.from_numpy(labels)
        self.mask = torch.from_numpy(mask)
        self.rows, self.masks = hashlib.sha256(), hashlib.sha256()
        self.initial = None
        self.used = self.empty = self.calls = 0

    def __call__(self, model, target, data, rows, goals, gamma):
        if self.initial is None:
            self.initial = state_digest(model)
        self.rows.update(np.asarray(rows,dtype=np.int64).tobytes())
        mask = self.mask[rows]
        self.masks.update(mask.numpy().tobytes())
        self.calls += 1
        self.used += int(mask.sum())
        self.empty += int(not mask.any())
        current = torch.from_numpy(data["ca3"][rows]).repeat_interleave(len(goals), 0)
        values = model(current, torch.as_tensor(goals).repeat(len(rows))).reshape(len(rows),len(goals),-1)
        actions = torch.as_tensor(data["action"][rows]).long()
        return values.gather(-1,actions[:,None,None].expand(-1,len(goals),1)).squeeze(-1), self.labels[rows], mask


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")


def run(output):
    config = fixed_config()
    if digest(DESIGN) != DESIGN_HASH or digest(GRID/"results.json") != GRID_RESULTS_HASH:
        raise ValueError("Prospective design or saved comparison changed")
    reference = json.loads((GRID/"results.json").read_text())
    prepared = json.loads((GRID/"prepared.json").read_text())
    protocol = json.loads((GRID/"pre_data_manifest.json").read_text())
    assert digest(GRID/"prepared.json") == reference["prepared_sha256"]
    assert digest(GRID/"pre_data_manifest.json") == reference["pre_data_manifest_sha256"]
    output.mkdir(parents=True,exist_ok=False)
    deps = [Path(__file__),DESIGN,GRID/"results.json",GRID/"prepared.json",GRID/"pre_data_manifest.json",
            *[Path(__file__).with_name(k) for k in ("neural.py","projected_grid.py","stationary_readout.py","detectors.py","finite.py","targets.py","runtime_adapter.py")]]
    # Pin actual model class files and environment before fitting.
    decoder, action, _ = original_classes()
    deps += [Path(decoder.__init__.__code__.co_filename),Path(action.__init__.__code__.co_filename)]
    deps += [Path(d["path"]) for d in prepared["datasets"].values()]
    hashes = {str(p):digest(p) for p in deps}
    for s in config.seeds:
        item=prepared["datasets"][str(s)]
        assert hashes[item["path"]] == item["sha256"]
    branch = tiny_branch()
    write_json(output/"protocol.json",dict(schema="intrmotiv/factual-order-grid/v1",started_utc=datetime.now(timezone.utc).isoformat(),
        tiny_preflight=branch, inputs=hashes, config=asdict(config), objective="unweighted MSE against signed observed order within16decision fixed window",numerical_threads=1))
    torch.set_num_threads(1)
    env = finite_view(load_environment(archived_path(GRID,protocol,ENVIRONMENT)))
    dg, goals = np.eye(16,dtype=np.float32),tuple(range(16))
    factory = lambda: StationaryReadout(16,config,decoder,action,SETTINGS,action_count=4)
    runs=[]
    for seed in config.seeds:
        folder=output/f"seed_{seed}";folder.mkdir()
        item=prepared["datasets"][str(seed)]
        with np.load(item["path"],allow_pickle=False) as archive:
            data={k:archive[k] for k in archive.files}
        current = detector_hits(torch.from_numpy(data["ca3"][:,:,0]),"winner").numpy()
        following = detector_hits(torch.from_numpy(data["successor_dg"]),"winner").numpy()
        valid=np.ones(len(following),bool)  # canonical grid records every actual successor, including cuts
        labels,mask,status=order_labels(current,np.where(following.any(1),following.argmax(1),-1),
              data["episode_id"],data["terminated"],data["truncated"],valid,config.horizon)
        batch=FactualBatch(labels,mask)
        model,training=fit_stationary(factory,data,goals,config,seed,batch_function=batch)
        expected={r["condition"]:r for r in reference["runs"] if r["seed"]==seed}
        for e in expected.values():
            assert batch.initial==e["initial_parameter_sha256"] and batch.rows.hexdigest()==e["batch_rows_sha256"]
        assert batch.calls==config.updates and batch.used==training["used_noninitial_goal_labels"] and batch.empty==0
        checkpoint=folder/"readout.pt";torch.save(model.state_dict(),checkpoint)
        before=state_digest(model)
        trials=evaluate_readout(model,env,dg,goals,config,seed)
        summary,first=summarize_trials(trials,env,config)
        fresh=factory();fresh.load_state_dict(torch.load(checkpoint,weights_only=True));fresh.eval()
        repeat=evaluate_readout(fresh,env,dg,goals,config,seed);summarize_trials(repeat,env,config)
        assert trials==repeat and before==state_digest(model) and before==state_digest(fresh)
        own=[r for r in trials if r["route"]=="first_hit"]
        w=np.mean([signed_identity({r["goal"]:json.loads(r["states"]) for r in own if r["start"]==s},s,goals,config.horizon) for s in goals])
        assert len(own)==240 and len(first)==3360 and np.isclose(w,summary["competing_first_contrast"])
        write_csv(folder/"trials.csv",trials);write_csv(folder/"competing_first.csv",first)
        result=dict(seed=seed,**summary,training=training,masked_sampled_labels=training["enumerated_goal_labels"]-batch.used,
          empty_minibatches=batch.empty, sampler_calls=batch.calls,initial_parameter_sha256=batch.initial,
          batch_rows_sha256=batch.rows.hexdigest(),usable_masks_sha256=batch.masks.hexdigest(),
          complete_path_status=status,unique_usable_replay_labels=int(mask.sum()),signed_own_order_mean=float(w),
          reached=sum(int(r["success"]) for r in own),checkpoint_sha256=digest(checkpoint),eval_state_sha256=before,
          saved_weight_replay_exact=True, frozen_inputs_unchanged=all(digest(Path(k))==v for k,v in hashes.items()),
          published_comparison={k:{j:v[j] for j in ("first_hit_success","competing_first_contrast","mean_decisions_nontrivial_queries","shortest_success_fraction")} for k,v in expected.items()})
        assert result["frozen_inputs_unchanged"]
        write_json(folder/"summary.json",result);runs.append(result)
        print(json.dumps({k:result[k] for k in ("seed","reached","competing_first_contrast","empty_minibatches")}),flush=True)
    write_json(output/"results.json",dict(schema="intrmotiv/factual-order-grid-results/v1",runs=runs,
        protocol_sha256=digest(output/"protocol.json"),archived_reference_sha256=GRID_RESULTS_HASH))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args().output)

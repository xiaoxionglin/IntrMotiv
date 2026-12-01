"""Audit whether a one-step DG4 witness identifies the action on independent replay."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree

from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash

HERE = Path(__file__).resolve().parent
GOAL = 4


def summarize(choices, hits, actions, episodes, random, baseline):
    result = {}
    for name, mask in (("uniform_first_actions",random), ("all_logged_actions",np.ones(len(random),bool))):
        triggered = mask & (choices >= 0)
        factual = triggered & (actions == choices)
        previous = triggered & (actions == baseline)
        result[name] = dict(eligible=int(mask.sum()),entries=int(hits[mask].sum()),flagged=int(triggered.sum()),
                            flagged_entries=int(hits[triggered].sum()), matched=int(factual.sum()),
                            matched_entries=int(hits[factual].sum()),matched_episodes=len(set(episodes[factual].tolist())),
                            changed_from_existing_action=int((triggered & (choices!=baseline)).sum()),
                            baseline_matched=int(previous.sum()),baseline_entries=int(hits[previous].sum()))
    return result


def probe(replay, library):
    meta = json.loads((HERE.parent.parent/"route_memory/library.json").read_text())
    if file_hash(replay)!=meta["replay_sha256"] or file_hash(library)!=meta["library_sha256"]:
        raise ValueError("Unregistered C05 replay or route library")
    with np.load(library) as archive:
        bank = dict(archive)
    with np.load(replay) as data:
        episodes = data["episode_id"]
        tr,te = episode_split(episodes,1/3,99)
        core = data["core"]
        current, all_states = state_codes(core,16,71)
        hits = (data["successor_dg"].argmax(axis=1)==GOAL) & (data["successor_dg"].max(axis=1)>0)
        random = data["random_action"]
        actions = data["action"]
        valid = data["successor_valid"]
    lo,hi = int(bank["start"]),int(bank["stop"])
    if not valid.all() or not np.array_equal(all_states[tr],bank["state"]) or not np.array_equal(actions[tr],bank["action"]):
        raise ValueError("Causal replay and route library are misaligned")
    features = ((core[:,lo:hi][:,bank["active"]] - bank["center"]) / bank["scale"]).astype(np.float32)
    if not np.array_equal(features[tr],bank["features"]):
        raise ValueError("Sensory transform differs from route library")
    eligible = te[current[te]!=GOAL]
    model = np.load(HERE.parent.parent/"dg4_arrival/dg4_one_step_policy.npz")
    baseline = model["planned_action"][all_states[eligible],GOAL]
    report = {}
    hit_train = tr[(current[tr]!=GOAL)&hits[tr]]
    for name, vectors in (("exact_state_and_sensor", core[:,lo:hi]),("exact_sensory_and_ca3",core[:,:hi])):
        def key(i):
            return int(all_states[i]),hashlib.blake2b(vectors[i].tobytes(),digest_size=16).digest()
        witnesses=defaultdict(list)
        for i in hit_train:
            witnesses[key(i)].append(i)
        opportunity_actions = {k:set() for k in witnesses}
        contradictions = set()
        for i in tr:
            k=key(i)
            if k in witnesses:
                action=int(actions[i])
                opportunity_actions[k].add(action)
                if not hits[i]:
                    contradictions.add((k,action))
        for full in (False,True):
            choices=np.full(len(eligible),-1)
            for j,i in enumerate(eligible):
                k=key(i)
                for w in witnesses.get(k,()):
                    action=actions[w]
                    if not full or (len(opportunity_actions[k])==5 and (k,int(action)) not in contradictions):
                        choices[j]=action
                        break
            report[name+("_all_actions_no_contradiction" if full else "")] = summarize(
                choices,hits[eligible],actions[eligible],episodes[eligible], random[eligible],baseline)
    choices=np.full(len(eligible),-1)
    for state in np.unique(all_states[eligible]):
        training=tr[all_states[tr]==state]
        query=np.flatnonzero(all_states[eligible]==state)
        if not len(training):
            continue
        tree=cKDTree(features[training])
        distance, index = tree.query(features[eligible[query]],k=min(32,len(training)))
        if np.ndim(index)==1:
            distance, index = distance[:,None], index[:,None]
        for j,dist,local in zip(query,distance,index):
            rows=training[local]
            positives=hits[rows]
            if positives.any():
                candidates=rows[positives]
                choices[j]=actions[candidates[np.lexsort((candidates,dist[positives]))[0]]]
    entry_neighborhoods = []
    for i in eligible[hits[eligible] & random[eligible]]:
        members = tr[all_states[tr] == all_states[i]]
        positives = hits[members]
        distances = np.linalg.norm(features[members] - features[i],axis=1)
        nearest_hit = float(distances[positives].min()) if positives.any() else None
        entry_neighborhoods.append(dict(episode=int(episodes[i]),state=int(all_states[i]),action=int(actions[i]),
                                        training_state_actions=len(members),training_entries=int(positives.sum()),
                                        matching_action_entries=int((positives & (actions[members] == actions[i])).sum()),
                                        closest_witness_rank=(1+int((distances<nearest_hit).sum()) if nearest_hit is not None else None)))
    report["nearest_32_same_state"] = summarize(choices,hits[eligible],actions[eligible],episodes[eligible],
                                                random[eligible],baseline)
    return dict(replay_sha256=meta["replay_sha256"],library_sha256=meta["library_sha256"],goal=GOAL,
                training_entries=len(hit_train),randomized_training_entries=int(random[hit_train].sum()),
                training_entry_episodes=len(set(episodes[hit_train].tolist())),heldout_randomized_entries=entry_neighborhoods,rules=report)


if __name__=="__main__":
    print(json.dumps(probe(Path(sys.argv[1]),Path(sys.argv[2])),indent=2,allow_nan=False))

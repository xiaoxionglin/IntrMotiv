"""Measure first-successor transfer with validation episodes disjoint from each candidate."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path[:0] = [str(BASE), str(BASE/"ordered_routes"), str(BASE/"route_memory")]
from order import OrderedRoutes
from action_duration.score import replay_panel, score_order, cluster_interval
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash


class Validation:
    """Hold out both the query episode and the candidate episode when scoring its first edge."""
    def __init__(self, library, episodes, random):
        self.library = library
        self.episodes = episodes
        self.groups = {}
        for index in np.flatnonzero(random):
            state = int(library.state[index])
            action = int(library.action[index])
            for group in ((2,state,action), (1,state//(library.goals+1),action), (0,0,action)):
                self.groups.setdefault(group,[]).append(index)
        self.groups = {k:np.asarray(v) for k,v in self.groups.items()}

    def probabilities(self, feature, state, candidates):
        lib = self.library
        probabilities = np.empty(len(candidates))
        for action in np.unique(lib.action[candidates]):
            indices = np.flatnonzero(lib.action[candidates]==action)
            remaining = set(self.episodes[candidates[indices]].tolist())
            for key in ((2,state,action), (1,state//(lib.goals+1),action), (0,0,action)):
                rows = self.groups.get(key)
                if not remaining or rows is None:
                    continue
                distance = np.square(lib.features[rows] - feature).sum(axis=1)
                ordered = rows[np.lexsort((rows,distance))]
                for episode in tuple(remaining):
                    valid = ordered[self.episodes[ordered]!=episode][:lib.neighbors]
                    if not len(valid):
                        continue
                    which = indices[self.episodes[candidates[indices]]==episode]
                    frequencies = np.bincount(lib.next_winner[valid],minlength=lib.goals+1) / len(valid)
                    probabilities[which] = frequencies[lib.next_winner[candidates[which]]]
                    remaining.remove(episode)
            if remaining:
                raise ValueError("No randomized action observations outside candidate episode")
        return probabilities


def choose(lib, validator, feature, state, winner, fallback):
    result = np.stack((fallback,fallback))
    predicted = np.full(result.shape, -1, dtype=int)
    if (state,) not in lib.indices:
        return result,predicted
    rows,tree = lib.indices[state,]
    distances, positions = tree.query(feature,k=min(lib.neighbors,len(rows)))
    candidates = rows[np.atleast_1d(positions)]
    distances = np.atleast_1d(distances)
    probability = validator.probabilities(feature,state,candidates)
    lib.seen.fill(False)
    if winner<lib.goals:
        lib.seen[winner]=True
    for goal in range(lib.goals):
        eligible = lib.times[candidates,goal] > 0
        if not eligible.any():
            continue
        best = eligible & (probability == probability[eligible].max())
        for policy,mask in enumerate((eligible,best)):
            subset = candidates[mask]
            selected = subset[lib.rank(subset,distances[mask],goal)]
            result[policy,goal] = lib.action[selected]
            predicted[policy,goal] = lib.next_winner[selected]
    return result,predicted


def toy():
    # On a branch with two possible mappings, one apparent immediate witness
    # disagrees with all independent repetitions; a two-step route is reproducible.
    state=np.array([0,0,1,0,0,0,0])
    action=np.array([0,1,1,0,0,1,1])
    winner=np.array([1,0,1,0,0,0,0])
    terminal=np.array([1,0,1,1,1,1,1],bool)
    lib=OrderedRoutes(np.arange(len(state))[:,None].astype(float),state,action,winner,terminal,2)
    validator=Validation(lib,np.array([0,1,1,2,3,4,5]),np.array([0,0,0,1,1,1,1],bool))
    acts,pred=choose(lib,validator,np.array([0.]),0,0,np.zeros(2,dtype=int))
    if acts[:,1].tolist()!=[0,1] or pred[:,1].tolist()!=[1,0]:
        raise ValueError("Toy failed to separate portability and speed")
    # At test, action zero enters a trap with winner zero, action one enters
    # a bridge with winner zero. From the bridge, the route's next action
    # (one) reaches the target. No action escapes the trap by decision two.
    actual_first,arrived=[],[]
    for first_action in acts[:,1]:
        winner_at={0:0,1:0,2:0,3:1}
        state=1 if first_action==0 else 2
        actual_first.append(winner_at[state])
        if first_action==1:
            bridge_action=int(lib.action[2])
            state=3 if bridge_action==1 else 1
        arrived.append(winner_at[state]==1)
    return dict(first_actions=acts[:,1].tolist(),predicted_first=pred[:,1].tolist(),
                actual_first=actual_first,arrived_by_two=arrived)


def probe(replay,packed):
    manifest=json.loads((BASE/"route_memory/library.json").read_bytes())
    if file_hash(packed)!=manifest["library_sha256"]:
        raise ValueError("Route library changed")
    panel=replay_panel(replay)
    with np.load(packed) as d, np.load(replay/"replay.npz") as raw:
        lib=OrderedRoutes(*(d[k] for k in ("features","state","action","next_winner","terminal")),16)
        ep=raw["episode_id"]
        tr,te=episode_split(ep,1/3,99)
        if set(ep[tr]) & set(ep[te]) or not np.array_equal(raw["action"][tr],lib.action):
            raise ValueError("Mismatch in episode partition or route rows")
        random=raw["random_action"][tr]
        validator=Validation(lib,ep[tr],random)
        features=(raw["core"][panel["rows"],int(d["start"]):int(d["stop"])][:,d["active"]]-d["center"])/d["scale"]
        y=raw["successor_dg"][panel["rows"]]
        actual=np.where(y.max(1)>0,y.argmax(1),16)
    with np.load(BASE/"randomized_native/policy.npz") as table:
        fallback=table["planned_action"].copy()
        fallback[:,4]=table["one_step_action"][:,4]
    actions,predictions=map(np.stack,zip(*(choose(lib,validator,x,s,w,fallback[s]) for x,s,w in
                                           zip(features,panel["detail"],panel["current"]))))
    # Verify the original branch against the actual deployed cold-start lookup.
    for i in np.linspace(0,len(features)-1,64,dtype=int):
        state,winner=panel["detail"][i],panel["current"][i]
        for goal in range(16):
            lib.begin()
            chosen=lib.choose(features[i],state,winner,goal,256,fallback[state,goal])
            if chosen!=actions[i,0,goal]:
                raise ValueError("Baseline action differs from published route selector")
    eligible=panel["current"][:,None]!=np.arange(16)
    weights=5*(actions==panel["factual_action"][:,None,None])
    supported=predictions[:,0,:]>=0
    if not np.array_equal(supported,predictions[:,1,:]>=0):
        raise ValueError("Candidate set changed")
    def score(metric,mask):
        out={}
        for name,val in zip(("ordered","validity","paired_change"),(metric[:,0],metric[:,1],metric[:,1]-metric[:,0])):
            out[name]=dict(percent=100*val[mask].sum()/mask.sum(),ci_pct=[100*x for x in cluster_interval(
                (val*mask).sum(1),mask.sum(1),panel["blocks"],panel["draws"])])
        return out
    def cohort(mask):
        result=dict(requests=int(mask.sum()), supported=int((mask&supported).sum()),
                    changed_action=int(((actions[:,0]!=actions[:,1])&mask).sum()),
                    matched_first=score(weights*(predictions==actual[:,None,None]),mask&supported))
        scope=mask&supported
        for j,name in enumerate(("ordered","validity")):
            pred=predictions[:,j,:]
            result[name+"_predicted"]=dict(
                same_as_current_pct=100*float((scope&(pred==panel["current"][:,None])).sum()/scope.sum()),
                silent_pct=100*float((scope&(pred==16)).sum()/scope.sum()),
                requested_pct=100*float((scope&(pred==np.arange(16))).sum()/scope.sum()))
        for h in (1,16):
            goal_hit=weights*(panel["times"][:,None,:]<=h)
            steering=[]
            for j in (0,1):
                _,own,alt=score_order(panel["times"],panel["current"],actions[:,j],panel["factual_action"],5,h)
                steering.append(own-alt)
            result[f"by_{h}"]=dict(arrival=score(goal_hit,mask),order=score(np.stack(steering,axis=1),mask))
        return result
    return dict(replay_sha256=manifest["replay_sha256"],library_sha256=manifest["library_sha256"],
                training_origins=int(random.sum()), heldout_origins=len(actual), toy=toy(),
                all=cohort(eligible),dg4=cohort(eligible & (np.arange(16)==4)))


if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("replay",type=Path)
    args.add_argument("library",type=Path)
    args=args.parse_args()
    print(json.dumps(probe(args.replay,args.library),indent=2,allow_nan=False))

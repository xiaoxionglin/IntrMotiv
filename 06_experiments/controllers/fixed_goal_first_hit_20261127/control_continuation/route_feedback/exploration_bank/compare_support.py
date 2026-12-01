"""Compare the frozen banks' cold-start route choices on identical randomized C05 origins."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def queries(replay, certificate):
    import hpc_runs.first_hit_control as package
    overlay = replay.parents[2]/"action_model_native_20261130_r1/overlay"
    if overlay.is_dir():
        package.__path__.insert(0,str(overlay))
    from hpc_runs.first_hit_control.randomized_action_probe import state_codes
    if digest(replay)!=certificate["replay_sha256"]:
        raise ValueError("Wrong replay")
    with np.load(replay) as archive:
        selected = np.isin(archive["episode_id"],certificate["test_episodes"]) & archive["random_action"]
        if not archive["successor_valid"][selected].all():
            raise ValueError("Unobserved one-action outcome")
        core = archive["core"][selected]
        winner,state = state_codes(core,16,certificate["expanded"])
        dg = archive["successor_dg"][selected]
        successor = np.where(dg.max(axis=1)>0,dg.argmax(axis=1),16)
        action = archive["action"][selected]
    return core,winner,state,action,successor


def choose(path, observations, fallback):
    from order import OrderedRoutes
    core,winner,state,_,_ = observations
    with np.load(path) as bank:
        rule = OrderedRoutes(*(bank[k] for k in ("features","state","action","next_winner","terminal")),16)
        raw = core[:,int(bank["start"]):int(bank["stop"])]
        features = (raw[:,bank["active"]] - bank["center"]) / bank["scale"]
    # A query starts at a fresh retrieval with no prior cursor or visited rival.
    actions = np.full((len(core),16),-1,dtype=np.int8)
    steps = np.full((len(core),16),-1,dtype=np.int16)
    for i,feature in enumerate(features):
        for goal in range(16):
            if winner[i] == goal:
                continue
            rule.begin()
            actions[i,goal] = rule.choose(feature,int(state[i]),int(winner[i]),goal,256,int(fallback[state[i],goal]))
            steps[i,goal] = 0 if rule.cursor is None else rule.end - rule.cursor + 1
    return actions,steps


def group_rates(mask, predicted, actual, hit):
    matched = mask & (predicted==actual)
    n = int(matched.sum())
    successes = int((matched & hit).sum())
    return dict(origins=int(mask.sum()), observed_entries=int((mask & hit).sum()),
                chosen_actions=np.bincount(predicted[mask],minlength=5).tolist(),
                randomized_action_matches=n, matched_entries=successes,
                observed_hit_fraction_among_matches=successes/n if n else None)


def summarize(choices,observations):
    _,_,_,actual,successor = observations
    result = {}
    for goal in range(16):
        by_bank = {}
        for name,(actions,times) in choices.items():
            step,act = times[:,goal],actions[:,goal]
            hit = successor==goal
            by_bank[name] = {k:group_rates(mask,act,actual,hit)
                             for k,mask in (("all",step>=0),("fallback",step==0),("one",step==1),("later",step>1))}
            count = by_bank[name]["all"]["origins"]
            for item in by_bank[name].values():
                item["fraction_of_eligible"] = item["origins"]/count
        a, t = choices["original"]
        b, u = choices["replacement"]
        changed = (a[:,goal]!=b[:,goal])
        by_bank["action_changed"] = int(changed.sum())
        by_bank["gained_one"] = int(((t[:,goal]!=1)&(u[:,goal]==1)).sum())
        by_bank["lost_one"] = int(((t[:,goal]==1)&(u[:,goal]!=1)).sum())
        result[goal] = by_bank
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("replay","original","replacement","corrected","bank_report","replay_report"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    bank_report=json.loads(args.bank_report.read_bytes())
    replay_report=json.loads(args.replay_report.read_bytes())
    expected={"original":bank_report["original_sha256"],"replacement":bank_report["outputs"]["replacement"]["sha256"]}
    if any(digest(getattr(args,name))!=sha for name,sha in expected.items()):
        raise ValueError("Wrong exploration bank")
    observations=queries(args.replay.resolve(),replay_report)
    with np.load(args.corrected) as d:
        fallback=d["planned_action"]
    choices={k:choose(getattr(args,k),observations,fallback) for k in expected}
    print(json.dumps(dict(banks=expected,replay=digest(args.replay),corrected=digest(args.corrected),
                          description="One fresh retrieval at each randomized origin; subsequent moves by original collector.",
                          randomized_origins=len(observations[0]),by_goal=summarize(choices,observations)),
                     indent=2,allow_nan=False))

"""Select one state-action entry using randomized training data and certify its frozen parent."""
import argparse
import json
from pathlib import Path

import numpy as np
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.support_analysis import file_hash

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent / "randomized_native"


def design(replay):
    cert = json.loads((PARENT / "report.json").read_text())
    if file_hash(replay) != cert["replay_sha256"] or file_hash(PARENT / "policy.npz") != cert["policy_sha256"]:
        raise ValueError("Frozen replay or parent policy has changed")
    with np.load(PARENT / "policy.npz") as policy:
        planned = policy["planned_action"]
        immediate = policy["one_step_action"]
    goal = 4
    with np.load(replay) as data:
        train = data["random_action"] & np.isin(data["episode_id"], cert["training_episodes"])
        _, detail = state_codes(data["core"][train], 16, cert["expanded"])
        dg = data["successor_dg"][train]
        event = (dg.max(axis=1) > 0) & (dg.argmax(axis=1) == goal)
        action = data["action"][train]
    counts = np.zeros((len(planned), 5), int)
    hits = np.zeros_like(counts)
    np.add.at(counts, (detail, action), 1)
    np.add.at(hits, (detail, action), event)
    choices = []
    for state, total in enumerate(counts):
        if state // 17 == goal or min(total) == 0:
            continue
        old, direct = int(planned[state, goal]), int(immediate[state, goal])
        if old == direct:
            continue
        # Occupancy-weighted estimated improvement in immediate arrival for a one-entry edit.
        difference = hits[state,direct] / total[direct] - hits[state,old] / total[old]
        if difference > 0:
            choices.append(dict(state=state, current=state//17, trace=state%17, old=old, direct=direct,
                                counts=total.tolist(), hits=hits[state].tolist(), score=total.sum()*difference))
    choices.sort(key=lambda c:(-c["score"], c["state"]))
    return dict(goal=goal, replay_sha256=cert["replay_sha256"], policy_sha256=cert["policy_sha256"],
                training_decisions=int(train.sum()), direct_column_differences=int((planned[:,goal]!=immediate[:,goal]).sum()),
                single=choices[0] if choices else None, eligible_positive_entries=choices)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay",type=Path)
    print(json.dumps(design(parser.parse_args().replay),indent=2))

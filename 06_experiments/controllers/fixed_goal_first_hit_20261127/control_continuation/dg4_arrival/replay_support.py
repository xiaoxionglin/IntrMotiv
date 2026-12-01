"""Measure opportunities to learn an action-specific DG4 entry in randomized exploration."""
import argparse
import json
from pathlib import Path
import numpy as np
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.support_analysis import file_hash

HERE=Path(__file__).resolve().parent


def support(replay):
    cert=json.loads((HERE.parent/"randomized_native/report.json").read_text())
    selected=json.loads((HERE/"design.json").read_text())["single"]["state"]
    if file_hash(replay)!=cert["replay_sha256"]:
        raise ValueError("Wrong replay")
    with np.load(replay) as d:
        random=d["random_action"]
        current,detail=state_codes(d["core"][random],16,cert["expanded"])
        dg=d["successor_dg"][random]
        next_id=np.where(dg.max(axis=1)>0,dg.argmax(axis=1),16)
        action,episodes=d["action"][random],d["episode_id"][random]
    result={}
    for split in ("training_episodes","test_episodes"):
        eligible=np.isin(episodes,cert[split]) & (current!=4)
        hit=(next_id==4) & eligible
        state=eligible & (detail==selected)
        result[split]=dict(eligible=int(eligible.sum()),entries=int(hit.sum()),episodes_with_entry=len(set(episodes[hit])),
                           cell_opportunities=np.bincount(action[state],minlength=5).tolist(),
                           cell_entries=np.bincount(action[state & hit],minlength=5).tolist())
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("replay",type=Path)
    print(json.dumps(support(p.parse_args().replay),indent=2))

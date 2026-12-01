"""Reproduce the two frozen tables and partition their DG4 differences by strict immediate gain."""
import argparse
import json
from pathlib import Path
import numpy as np
from hpc_runs.first_hit_control.randomized_action_probe import state_codes, model_tables
from hpc_runs.first_hit_control.support_analysis import file_hash

HERE=Path(__file__).resolve().parent


def identify(replay):
    parent=HERE.parent/"randomized_native"
    cert=json.loads((parent/"report.json").read_text())
    if file_hash(replay)!=cert["replay_sha256"]:
        raise ValueError("Wrong exploratory dataset")
    with np.load(replay) as d:
        m=d["random_action"] & np.isin(d["episode_id"],cert["training_episodes"])
        current,s=state_codes(d["core"][m],16,cert["expanded"])
        nxt,t=state_codes(d["successor_core"][m],16,cert["expanded"])
        model=model_tables(current,s,d["action"][m],nxt,t,d["physical_done"][m],16,5,history=True,sham=False)
    with np.load(parent/"policy.npz") as fit:
        for name in ("planned_action","one_step_action"):
            if not np.array_equal(fit[name],model[name]):raise ValueError("Parent fit did not reproduce")
    p,direct=model["planned_action"][:,4],model["one_step_action"][:,4]
    i=np.arange(len(p))
    prob=model["conditional"][:,:,4]
    strict=prob[i,direct]>prob[i,p]
    tied=(p!=direct)&~strict
    eligible=s[current!=4]
    return dict(parent_sha256=cert["policy_sha256"],strict=i[strict].tolist(),ties=i[tied].tolist(),
                randomized_eligible=len(eligible),strict_rows=int(strict[eligible].sum()),tie_rows=int(tied[eligible].sum()),
                zero_hit_tie_rows=int(((prob[eligible].max(axis=1)==0)&tied[eligible]).sum()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("replay",type=Path)
    print(json.dumps(identify(p.parse_args().replay),indent=2))

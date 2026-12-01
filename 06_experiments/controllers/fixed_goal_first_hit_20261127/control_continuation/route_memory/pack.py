"""Pack only training routes and the existing pre-command sensory channels for lookup."""
import argparse
import json
from pathlib import Path
import numpy as np
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import file_hash


def pack(replay,path):
    meta=json.loads((replay/"metadata.json").read_text())
    signature="765738a4a98a6f81a7cdef84208f2a27991a9202051ed36966382cfc134e2b73"
    if file_hash(replay/"replay.npz")!=signature or meta["dataset_sha256"]!=signature:
        raise ValueError("Unexpected replay")
    start,stop=meta["eligibility"]["half_open_slices"]["physical_bypass"]
    with np.load(replay/"replay.npz") as d:
        tr,te=episode_split(d["episode_id"],1/3,99)
        assert not np.intersect1d(d["episode_id"][tr],d["episode_id"][te]).size
        assert d["successor_valid"][tr].all()
        core=d["core"][tr]
        _,state=state_codes(core,16,71)
        raw=core[:,start:stop].astype(float)
        active=np.ptp(raw,axis=0)>0
        center=raw[:,active].mean(axis=0)
        scale=raw[:,active].std(axis=0)
        features=(raw[:,active]-center)/scale
        dg=d["successor_dg"][tr]
        next_winner=np.where(dg.max(axis=1)>0,dg.argmax(axis=1),16)
        terminal=d["physical_done"][tr]
        if not terminal[np.flatnonzero(np.diff(d["episode_id"][tr]))].all():
            raise ValueError("Route crossed episode boundary")
        # A truncated end of exploration has no observed suffix.
        terminal[-1]=True
        np.savez_compressed(path,features=features.astype(np.float32),state=state.astype(np.int16),
                            action=d["action"][tr],next_winner=next_winner.astype(np.int8),terminal=terminal,
                            start=start,stop=stop,center=center,scale=scale,active=active)
    return dict(replay_sha256=signature,training_rows=len(tr),heldout_rows=len(te),library_sha256=file_hash(path))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("replay",type=Path)
    p.add_argument("path",type=Path)
    args=p.parse_args()
    print(json.dumps(pack(args.replay,args.path),indent=2))

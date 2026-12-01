"""Exact action tapes on recognized origins; a sensory action model and route recall elsewhere."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch

from fit import digest,load_tapes,observation
from memory import KnownRoutes,fingerprint
from partition import assign
from policy import RouteLibrary

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"independent_planner_64_20261130_r1"
TRAIN=HERE.parent/"landmark_evidence_20261201_r1"

def run(kind,b,goals):
    model_info=json.loads((HERE/"models.json").read_text())
    packets,hashes=load_tapes(TRAIN)
    if hashes!=model_info["tapes"] or digest(HERE/f"{kind}.npz")!=model_info["models"][kind]["hash"]:
        raise ValueError("Changed sensory readout or library")
    known=KnownRoutes([dict(keys=p["key"][:-1],actions=p["actions"],winners=p["winner"][1:]) for p in packets])
    with np.load(HERE/f"{kind}.npz") as f:model=dict(f)
    with np.load(HERE/"library.npz") as d:
        routelib=RouteLibrary(d["features"],d["state"],d["action"],d["next_winner"],d["terminal"],16)
        lo,hi,active,center,scale=(d[k] for k in ("start","stop","active","center","scale"))
    spec=importlib.util.spec_from_file_location("independent_worker",OLD/"worker.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    parent=OLD/f"block_{b:02}"/"starts"
    old.HERE=HERE/"shards"/f"{kind}_{b}_{goals[0]}"
    old.HERE.mkdir(parents=True,exist_ok=True)
    table=old.load(b)
    engine,plan,report,_=table.environment()
    engine.authenticated_packet(parent,[old.SIGNED])
    start=torch.load(parent/"starts.pt",map_location="cpu",weights_only=True)["fresh"][b%16][0]
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable,state_codes
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    with np.load(table.WORK/"policy.npz") as f:weights=f["planned_action"].copy();weights[:,4]=f["one_step_action"][:,4]
    def callback(api,adapter,evaluator):
        class Acting(ActionTable):
            def forward(self,core,commands,remaining):
                x=core.detach().cpu().numpy()
                winners,states=state_codes(x,16,71)
                w,s,g,h=int(winners[0]),int(states[0]),int(commands.item()),int(remaining.item())
                a=known.choose(fingerprint(x[0,:1149]),w,g,h)
                if a is None and h>192:
                    z=(api["actor"].encoder.DG_projection.last_pre_threshold_logits.detach().cpu().numpy()
                       if kind=="dense" else x[:,:1136:71])
                    features=observation(z,x[:,1136:1149],states,model)
                    cell=assign(features,winners,model["centers"],model["labels"])[0]
                    a=int(model["policy"][cell,g])
                if a is None:
                    feature=(x[0,int(lo):int(hi)][active]-center)/scale
                    a=routelib.choose(feature,s,w,g,h,int(weights[s,g]))
                else:
                    routelib.cursor=None
                    routelib.previous=(s,a)
                out=core.new_zeros((1,5))
                out[0,a]=1
                return out
        acting=Acting(weights,GoalLayout(**report["layout"]),report["expanded"],5).eval()
        for g in goals:
            dest=HERE/"results"/f"{b}_{kind}_{g}"
            binding=[digest(HERE/"release.sha256"),digest(HERE/"models.json"),digest(parent/"receipt.json"),b,kind,g]
            if not dest.exists():
                known.begin()
                routelib.begin()
                before=api["decisions"]()
                rows=evaluator.execute_trial(api,acting,policy="first_hit",start=start,command=g,targets=list(range(16)),horizon=256)
                rows.sort(key=lambda r:r["target"])
                own=rows[g]
                if (not own["exact_start_verified"] or own["source"]!=b%16 or
                        [r["target"] for r in rows]!=list(range(16)) or api["decisions"]()-before!=len(start["prefix"])+own["elapsed"]):
                    raise ValueError("Unmatched trial")
                engine.gate_state(api,adapter,evaluator,plan)
                compact=dict(block=b,source=b%16,seed=start["seed"],policy=kind,command=g,issued=True,elapsed=own["elapsed"],
                         censored=own["censored"],times=[r["hit_time"] for r in rows],exact=known.exact,exact_steps=known.exact_steps)
                with engine.packet(dest) as tmp:
                    engine.write(tmp/"compact.json",compact)
                    engine.write(tmp/"trajectory.json",own)
                    engine.write(tmp/"receipt.json",dict(binding=binding,files={n:digest(tmp/n) for n in ("compact.json","trajectory.json")}))
            engine.authenticated_packet(dest,binding)
    with engine.lock(table.WORK,"evidence"):
        engine.native(table.WORK,plan,callback)

if __name__=="__main__":run(sys.argv[1],int(sys.argv[2]),list(map(int,sys.argv[3:])))

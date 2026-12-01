"""Execute fixed feedback policies, one disjoint command shard per allocated job."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch

from model import posterior
from policy import RouteLibrary

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"independent_planner_64_20261130_r1"


def run(block,kind,goals, *, route_adapter=None):
    """Optionally replace the route library and query feature on the same native trials.

    The adapter receives the open bank, corrected fallback table and runtime report.
    Its feature callable receives the current core and the frozen actor after encode.
    """
    spec=importlib.util.spec_from_file_location("independent_worker",OLD/"worker.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    parent=OLD/f"block_{block:02}"/"starts"
    old.HERE=HERE/"shards"/f"{block}_{kind}_{goals[0]}"
    old.HERE.mkdir(parents=True,exist_ok=True)
    table=old.load(block)
    engine,plan,report,_=table.environment()
    engine.authenticated_packet(parent,[old.SIGNED])
    start=torch.load(parent/"starts.pt",map_location="cpu",weights_only=True)["fresh"][block%16][0]
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable,state_codes
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    with np.load(table.WORK/"policy.npz") as fit:
        weights=fit["planned_action"].copy()
        weights[:,4]=fit["one_step_action"][:,4]
    if kind=="route":
        with np.load(HERE/"library.npz") as d:
            if route_adapter is None:
                library=RouteLibrary(d["features"],d["state"],d["action"],d["next_winner"],d["terminal"],16)
                lower,upper,active,center,scale=(d[k] for k in ("start","stop","active","center","scale"))
                def route_feature(x, actor):
                    return (x[0,int(lower):int(upper)][active]-center)/scale
            else:
                library,route_feature=route_adapter(d,weights,report)
    elif kind=="filter":
        with np.load(HERE/"filter.npz") as d:
            kernels,q,switch=d["kernels"],d["q"],float(d["switch"])
    else:
        raise ValueError(kind)

    class Acting(ActionTable):
        def begin(self):
            self.previous=None
            self.belief=np.full(2,.5)
            if kind=="route":library.begin()
        def forward(self,core,commands,remaining):
            x=core.detach().cpu().numpy()
            winners,states=state_codes(x,16,report["expanded"])
            s,g=int(states[0]),int(commands.item())
            if kind=="route":
                feature=route_feature(x,frozen_actor)
                action=library.choose(feature,s,int(winners[0]),g,int(remaining.item()),int(weights[s,g]))
            else:
                if self.previous is not None:
                    prev,act=self.previous
                    self.belief=posterior(self.belief,kernels[:,prev,act,s],switch)
                action=int((self.belief @ q[:,s,:,g]).argmax())
                self.previous=(s,action)
            out=core.new_zeros((1,report["actions"]))
            out[0,action]=1
            return out

    acting=Acting(weights,GoalLayout(**report["layout"]),report["expanded"],report["actions"]).eval()
    frozen_actor=None
    def callback(api,adapter,evaluator):
        nonlocal frozen_actor
        frozen_actor=api["actor"]
        for g in goals:
            dest=HERE/"results"/f"{block}_{kind}_{g}"
            binding=[table.digest(HERE/"release.sha256"),table.digest(parent/"receipt.json"),block,kind,g]
            if not dest.exists():
                acting.begin()
                before=api["decisions"]()
                rows=evaluator.execute_trial(api,acting,policy="first_hit",start=start,command=g,
                                             targets=list(range(16)),horizon=256)
                rows.sort(key=lambda r:r["target"])
                own=rows[g]
                if (not own["exact_start_verified"] or own["source"]!=block%16 or
                        [r["target"] for r in rows]!=list(range(16)) or
                        api["decisions"]()-before!=len(start["prefix"])+own["elapsed"]):
                    raise ValueError("Invalid matched replay")
                engine.gate_state(api,adapter,evaluator,plan)
                compact=dict(block=block,source=own["source"],seed=start["seed"],policy=kind,command=g,
                      issued=True,elapsed=own["elapsed"],censored=own["censored"],times=[r["hit_time"] for r in rows])
                if kind=="route":compact.update(retrievals=library.retrievals,fallbacks=library.fallbacks)
                if kind=="route" and hasattr(library, "stats"):
                    compact["feedback_stats"] = library.stats()
                with engine.packet(dest) as tmp:
                    engine.write(tmp/"compact.json",compact)
                    engine.write(tmp/"trajectory.json",own)
                    engine.write(tmp/"receipt.json",dict(binding=binding,files={
                        n:table.digest(tmp/n) for n in ("compact.json","trajectory.json")}))
            engine.authenticated_packet(dest,binding)
    with engine.lock(table.WORK,"feedback"):
        engine.native(table.WORK,plan,callback)


if __name__=="__main__":
    run(int(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[3:])))

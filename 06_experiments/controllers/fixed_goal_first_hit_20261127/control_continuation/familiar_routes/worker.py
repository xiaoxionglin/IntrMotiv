"""Goal-blind collection and frozen familiar/novel-start evaluation on allocated DMLab workers."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch

from memory import KnownRoutes,fingerprint
from policy import RouteLibrary

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"independent_planner_64_20261130_r1"


def run(mode,b,items):
    spec=importlib.util.spec_from_file_location("independent_worker",OLD/"worker.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    parent=OLD/f"block_{b:02}"/"starts"
    old.HERE=HERE/"shards"/f"{mode}_{b}_{items[0]}"
    old.HERE.mkdir(parents=True,exist_ok=True)
    table=old.load(b)
    engine,plan,report,_=table.environment()
    engine.authenticated_packet(parent,[old.SIGNED])
    start=torch.load(parent/"starts.pt",map_location="cpu",weights_only=True)["fresh"][b%16][0]
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable,state_codes
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    binding=[table.digest(HERE/"release.sha256"),table.digest(parent/"receipt.json")]
    def collect(api,adapter,evaluator):
        for tape in items:
            dest=HERE/"tapes"/f"{b}_{tape}"
            key=[*binding,b,tape]
            if not dest.exists():
                rng=np.random.default_rng(140003+100*b+tape)
                obs,rec=api["replay"](start["seed"],start["prefix"])
                if not evaluator._same_signature(start["signature"],api["signature"](obs,rec)):
                    raise ValueError("Calibration start mismatch")
                _,core,rec=api["encode"](obs,rec,0)
                keys,actions,winners,states,senses=[],[],[],[],[]
                censored=False
                for step in range(256):
                    x=core.detach().cpu().numpy()
                    _,state=state_codes(x,16,71)
                    if tape%2==0 or step==0 or rng.random()<.25:
                        action=int(rng.integers(5))
                    obs,done=api["advance"](action)
                    if done:
                        censored=True
                        break
                    keys.append(np.frombuffer(fingerprint(x[0,:1149]),dtype=np.uint8))
                    states.append(int(state[0]))
                    senses.append(x[0,1136:1149].copy())
                    _,core,rec=api["encode"](obs,rec,0)
                    winner,_=state_codes(core.detach().cpu().numpy(),16,71)
                    actions.append(action)
                    winners.append(int(winner[0]))
                engine.gate_state(api,adapter,evaluator,plan)
                with engine.packet(dest) as tmp:
                    np.savez_compressed(tmp/"tape.npz",keys=keys,actions=actions,winners=winners,
                                        states=states,senses=senses,censored=censored)
                    engine.write(tmp/"receipt.json",dict(binding=key,files={"tape.npz":table.digest(tmp/"tape.npz")}))
            engine.authenticated_packet(dest,key)
    def evaluate(api,adapter,evaluator):
        packets=[]
        hashes=[]
        for src in (0,5):
            prior=OLD/f"block_{src:02}"/"starts/receipt.json"
            for t in range(8):
                folder=HERE/"tapes"/f"{src}_{t}"
                engine.authenticated_packet(folder,[binding[0],table.digest(prior),src,t])
                hashes.append(table.digest(folder/"tape.npz"))
                with np.load(folder/"tape.npz") as d:packets.append(dict(d))
        known=KnownRoutes(packets)
        with np.load(HERE/"library.npz") as d:
            lo,hi,active,center,scale=(d[k] for k in ("start","stop","active","center","scale"))
            extra=[((p["senses"][:,active]-center)/scale).astype(np.float32) for p in packets]
            features=np.concatenate([d["features"],*extra])
            states=np.concatenate([d["state"],*[p["states"] for p in packets]])
            actions=np.concatenate([d["action"],*[p["actions"] for p in packets]])
            winners=np.concatenate([d["next_winner"],*[p["winners"] for p in packets]])
            terminal=np.concatenate([d["terminal"],*[np.arange(len(p["actions"]))==len(p["actions"])-1 for p in packets]])
            library=RouteLibrary(features,states,actions,winners,terminal,16)
        with np.load(table.WORK/"policy.npz") as d:
            weights=d["planned_action"].copy()
            weights[:,4]=d["one_step_action"][:,4]
        class Acting(ActionTable):
            def forward(self,core,commands,remaining):
                x=core.detach().cpu().numpy()
                w,s=state_codes(x,16,71)
                state,g,budget=int(s[0]),int(commands.item()),int(remaining.item())
                a=known.choose(fingerprint(x[0,:1149]),int(w[0]),g,budget)
                if a is None:
                    feat=(x[0,int(lo):int(hi)][active]-center)/scale
                    a=library.choose(feat,state,int(w[0]),g,budget,weights[state,g])
                else:
                    library.cursor=None
                    library.previous=(state,a)
                out=core.new_zeros((1,5))
                out[0,a]=1
                return out
        acting=Acting(weights,GoalLayout(**report["layout"]),report["expanded"],5).eval()
        for g in items:
            dest=HERE/"results"/f"{b}_{g}"
            key=[*binding,hashes,b,g]
            if not dest.exists():
                known.begin()
                library.begin()
                before=api["decisions"]()
                rows=evaluator.execute_trial(api,acting,policy="first_hit",start=start,command=g,
                                             targets=list(range(16)),horizon=256)
                rows.sort(key=lambda r:r["target"])
                own=rows[g]
                if (not own["exact_start_verified"] or own["source"]!=b%16 or
                        [r["target"] for r in rows]!=list(range(16)) or
                        api["decisions"]()-before!=len(start["prefix"])+own["elapsed"]):
                    raise ValueError("Incomplete matched trial")
                engine.gate_state(api,adapter,evaluator,plan)
                row=dict(block=b,source=own["source"],seed=start["seed"],policy="familiar",command=g,
                         issued=True,elapsed=own["elapsed"],censored=own["censored"],times=[r["hit_time"] for r in rows],
                         exact=known.exact,exact_steps=known.exact_steps)
                with engine.packet(dest) as tmp:
                    engine.write(tmp/"compact.json",row)
                    engine.write(tmp/"trajectory.json",own)
                    engine.write(tmp/"receipt.json",dict(binding=key,files={n:table.digest(tmp/n) for n
                                                                          in ("compact.json","trajectory.json")}))
            engine.authenticated_packet(dest,key)
    with engine.lock(table.WORK,"known_routes"):
        engine.native(table.WORK,plan,collect if mode=="collect" else evaluate)


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),list(map(int,sys.argv[3:])))

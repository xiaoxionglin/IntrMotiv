"""Restore an observable motor prefix and replay a witnessed route from its endpoint."""
import importlib.util
import sys
from pathlib import Path
import numpy as np
import torch

from fit import digest, load_tapes
from memory import fingerprint
from routes import Anchor, Replay

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"independent_planner_64_20261130_r1"
TRAIN=HERE.parent/"landmark_evidence_20261201_r1"


def restore_query(api, evaluator, basis, movements, state_codes):
    """Rebuild the post-prefix trial start and the observable history used at query time."""
    obs, rec = api["replay"](basis["seed"], basis["prefix"])
    if not evaluator._same_signature(basis["signature"], api["signature"](obs, rec)):
        raise ValueError("Original prefix mismatch")
    trace = []
    for t in range(len(movements) + 1):
        if t == len(movements):
            # execute_trial re-encodes this same frame after restoring the full prefix.
            signature = api["signature"](obs, rec)
        _, core, rec = api["encode"](obs, rec, 0)
        features = core.detach().cpu().numpy()
        winner, _ = state_codes(features, 16, 71)
        trace.append((fingerprint(features[0, :1149]), int(winner[0])))
        if t < len(movements):
            obs, done = api["advance"](movements[t])
            if done:
                raise ValueError("Episode ended inside the registered motor prefix")
    start = dict(basis, source=trace[-1][1], prefix=[*basis["prefix"], *movements],
                 signature=signature)
    return start, trace


def run(mode,block,previous,goals, *, panel=None, prepared_bank=None, query_prefix=None,
        reference_trace=None):
    deep = query_prefix is not None
    movements = list(map(int, query_prefix)) if deep else [previous]
    if not 0 < len(movements) < 256 or any(a not in range(5) for a in movements):
        raise ValueError("Invalid query motor prefix")
    if deep and (reference_trace is None or prepared_bank is None):
        raise ValueError("A registered prefix needs a certified reference trace and bank")
    previous = movements[-1]
    legacy = panel is None and prepared_bank is None
    if legacy and (block not in (34,42) or previous not in (3,4) or mode not in ("history","sensory")):
        raise ValueError("Unregistered interior condition")
    use_history = mode == "history" or not legacy
    blind = mode == "blind"
    if prepared_bank is not None:
        bank, hashes = prepared_bank(HERE,mode,block,previous)
    else:
        packets, hashes = load_tapes(TRAIN) if legacy else panel.load(HERE,mode,block,previous)
        bank={}
        for p in packets:
            order=p["actions"]
            key=bytes(p["key"][1])
            if use_history:
                key=(bytes(p["key"][0]),int(order[0]),key)
            source=int(p["winner"][1])
            anchor=bank.setdefault(key,Anchor(source))
            if anchor.source!=source:raise ValueError("Conflicting winner at same key")
            anchor.observe(order[1:],p["winner"][2:])
    replay=Replay(bank,blind=blind)
    spec=importlib.util.spec_from_file_location("independent_worker",OLD/"worker.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    parent=OLD/f"block_{block:02}"/"starts"
    label = f"{block}_{mode}" if deep else f"{block}_{previous}_{mode}"
    old.HERE=HERE/"shards"/f"{mode}_{block}_{previous}_{goals[0]}"
    old.HERE.mkdir(parents=True,exist_ok=True)
    table=old.load(block)
    engine,plan,report,_=table.environment()
    engine.authenticated_packet(parent,[old.SIGNED])
    basis=torch.load(parent/"starts.pt",map_location="cpu",weights_only=True)["fresh"][block%16][0]
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable,state_codes
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    def callback(api,adapter,evaluator):
        start, trace = restore_query(api, evaluator, basis, movements, state_codes)
        if deep and trace != reference_trace:
            raise ValueError("Registered approach failed to reproduce its discovery observations")
        source = start["source"]
        if legacy and source!=16:raise ValueError("Unexpected silent-state qualification")
        origin, key = trace[-2][0], trace[-1][0]
        expected=(origin,previous,key) if use_history else key
        if (legacy or deep) and expected not in bank:raise ValueError("Perturbed observable does not match held tape")
        class Acting(ActionTable):
            def forward(self,core,commands,remaining):
                x=core.detach().cpu().numpy()
                w,_=state_codes(x,16,71)
                key=fingerprint(x[0,:1149])
                if use_history:key=(origin,previous,key)
                if deep and replay.steps == 0 and key != expected:
                    raise ValueError("Issued query differs from the restored history")
                a=replay.choose(key,int(w[0]),int(commands.item()))
                logits=core.new_zeros((1,5))
                logits[0,a]=1
                return logits
        with np.load(table.WORK/"policy.npz") as f:zeros=np.zeros_like(f["planned_action"])
        acting=Acting(zeros,GoalLayout(**report["layout"]),report["expanded"],5).eval()
        for g in goals:
            dest=HERE/"results"/f"{label}_{g}"
            seal=[digest(HERE/"release.sha256"),digest(parent/"receipt.json"),hashes,block,movements if deep else previous,mode,g]
            if not dest.exists():
                replay.begin()
                before=api["decisions"]()
                rows=evaluator.execute_trial(api,acting,policy="first_hit",start=start,command=g,
                                             targets=list(range(16)),horizon=256-len(movements))
                rows.sort(key=lambda x:x["target"])
                own=rows[g]
                if (not own["exact_start_verified"] or own["source"]!=source or
                    [x["target"] for x in rows]!=list(range(16)) or
                    api["decisions"]()-before!=len(start["prefix"])+own["elapsed"]):
                    raise ValueError("Incomplete matched perturbation")
                anchor=bank.get(expected)
                chosen=None if anchor is None else (anchor.blind if blind else anchor.routes.get(g,anchor.blind))
                steps=own["elapsed"]
                observed=[x["winner"][0] if x["winner"] else 16 for x in own["trajectory"][1:]]
                exact=(chosen is not None and own["executed_actions"]==chosen.actions[:steps].tolist() and
                       observed==chosen.winners[:steps].tolist())
                engine.gate_state(api,adapter,evaluator,plan)
                compact=dict(block=block,action=previous,source=source,seed=start["seed"],policy=mode,command=g,
                             issued=True,elapsed=steps,censored=own["censored"],times=[x["hit_time"] for x in rows],
                             approach_matched=anchor is not None,route_supported=replay.supported,prefix_verified=exact,origin=key.hex(),
                             pose=own["trajectory"][0]["position"],rotation=own["trajectory"][0]["rotation"])
                if deep:
                    compact.update(prefix=movements, query_key=[origin.hex(), previous, key.hex()])
                with engine.packet(dest) as tmp:
                    engine.write(tmp/"compact.json",compact)
                    engine.write(tmp/"trajectory.json",own)
                    engine.write(tmp/"receipt.json",dict(binding=seal,files={n:digest(tmp/n) for n in
                                                                           ("compact.json","trajectory.json")}))
            engine.authenticated_packet(dest,seal)
    with engine.lock(table.WORK,"perturb"):
        engine.native(table.WORK,plan,callback)

if __name__=="__main__":run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),list(map(int,sys.argv[4:])))

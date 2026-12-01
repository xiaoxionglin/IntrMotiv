"""Reward-free tapes from independent starts with the existing raw and processed DG channels."""
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch

from memory import fingerprint

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"independent_planner_64_20261130_r1"


def run(b,tapes, *, action_stream=None):
    if b not in range(32,48) or (action_stream is None and any(t not in range(4) for t in tapes)):raise ValueError("Unexpected calibration row")
    spec=importlib.util.spec_from_file_location("independent_worker",OLD/"worker.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    parent=OLD/f"block_{b:02}"/"starts"
    old.HERE=HERE/"shards"/f"collect_{b}_{tapes[0]}"
    old.HERE.mkdir(parents=True,exist_ok=True)
    table=old.load(b)
    engine,plan,report,_=table.environment()
    engine.authenticated_packet(parent,[old.SIGNED])
    start=torch.load(parent/"starts.pt",map_location="cpu",weights_only=True)["fresh"][b%16][0]
    from hpc_runs.first_hit_control.randomized_action_adapter import state_codes
    binding=[table.digest(HERE/"release.sha256"),table.digest(parent/"receipt.json")]
    def collect(api,adapter,evaluator):
        def observe(core):
            x=core.detach().cpu().numpy()
            w,s=state_codes(x,16,71)
            logits=api["actor"].encoder.DG_projection.last_pre_threshold_logits
            if logits is None:raise ValueError("No frozen DG evidence")
            z=logits.detach().cpu().numpy()[0].copy()
            if z.shape!=(16,) or not np.isfinite(z).all():raise ValueError("Bad visual scores")
            return dict(key=np.frombuffer(fingerprint(x[0,:1149]),dtype=np.uint8),state=int(s[0]),winner=int(w[0]),
                        logits=z,post=x[0,:1136:71].copy(),sensor=x[0,1136:1149].copy())
        for t in tapes:
            dest=HERE/"tapes"/f"{b}_{t}"
            seal=[*binding,b,t]
            if not dest.exists():
                rng=np.random.default_rng(140003+100*b+t)
                obs,rec=api["replay"](start["seed"],start["prefix"])
                if not evaluator._same_signature(start["signature"],api["signature"](obs,rec)):raise ValueError("Start mismatch")
                _,core,rec=api["encode"](obs,rec,0)
                data=[observe(core)]
                actions=[]
                ended=False
                stream = action_stream(b, t) if action_stream else None
                if stream is not None and (len(stream) != 256 or any(a not in range(5) for a in stream)):
                    raise ValueError("Invalid discovery action stream")
                for step in range(256):
                    if stream is not None:
                        a = int(stream[step])
                    elif t%2==0 or step==0 or rng.random()<.25:a=int(rng.integers(5))
                    obs,done=api["advance"](a)
                    if done:
                        ended=True
                        break
                    _,core,rec=api["encode"](obs,rec,0)
                    data.append(observe(core))
                    actions.append(a)
                engine.gate_state(api,adapter,evaluator,plan)
                with engine.packet(dest) as tmp:
                    np.savez_compressed(tmp/"tape.npz",actions=actions,unknown_terminal=ended,
                                        **{k:np.asarray([row[k] for row in data]) for k in data[0]})
                    engine.write(tmp/"receipt.json",dict(binding=seal,files={"tape.npz":table.digest(tmp/"tape.npz")}))
            engine.authenticated_packet(dest,seal)
    with engine.lock(table.WORK,"calibrate"):
        engine.native(table.WORK,plan,collect)


if __name__=="__main__":run(int(sys.argv[1]),list(map(int,sys.argv[2:])))

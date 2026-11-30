"""Score the frozen student once on each authenticated pre-action core from the four branches."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from hpc_runs.first_hit_control.stationary_replay_cli import construct_stationary
from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from worker import CONTROLS, digest, classify

HERE=Path(__file__).resolve().parent
RELEASE_SHA="30a1ed80fb205d1fae2192b137e225c1caa8a5c811c116a35dd186cf3e7e4561"


def read(path):
    return json.loads(path.read_text())


def load_student(runtime,replay):
    fitted=HERE.parent/"planner_distillation/fit"
    report=read(fitted/"native.json")
    name="decoder_and_final_layer"
    weights=fitted/f"{name}.pt"
    if (any(digest(runtime/n)!=expected for n,expected in report["runtime_sha256"].items())
            or any(digest(replay/n)!=expected for n,expected in report["inputs"].items())
            or digest(weights)!=report["students"][name]["weights_sha256"]):
        raise ValueError("Runtime arithmetic, replay or frozen weights differ from the trained student")
    meta=read(replay/"metadata.json")
    snapshot=torch.load(replay/"decoder_state.pt",weights_only=True,map_location="cpu")
    model=construct_stationary(dict(snapshot,eligibility=meta["eligibility"],fit_config={"horizon":1},gamma=.99),runtime)
    model.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"),strict=True)
    return model.eval().requires_grad_(False),digest(weights)


def score(native,runtime,replay):
    inputs=read(HERE/"inputs.json")
    receipt=read(native/"receipt.json")
    binding=[RELEASE_SHA,inputs["engine_plan_sha256"],inputs["donor_checkpoint"]]
    if (receipt["binding"]!=binding or set(receipt["files"])!={"results.json","initial_cores.npz"}
            or any(digest(native/n)!=expected for n,expected in receipt["files"].items())):
        raise ValueError("Unverified native pilot artifacts")
    native_report=read(native/"results.json")
    if (native_report["binding"]!=binding or not native_report["qualified"]
            or classify(inputs["starts"], native_report["trials"])!=native_report["pairs"]):
        raise ValueError("Four-start branch evidence failed qualification")
    model,weights=load_student(runtime,replay)
    result=[]
    teacher=HERE.parent/"randomized_native"
    table_file=teacher/"policy.npz"
    fit=read(teacher/"report.json")
    if digest(table_file)!=fit["policy_sha256"]:
        raise ValueError("Frozen teacher changed")
    with np.load(native/"initial_cores.npz") as cores, np.load(table_file) as tables, torch.inference_mode():
        if set(cores)!={f"s{s}_r{r}" for s,r in CONTROLS}:
            raise ValueError("Missing or extra pre-action cores")
        for rec in inputs["starts"]:
            source,repeat=rec["source"],rec["repeat"]
            key=f"s{source}_r{repeat}"
            core=cores[key]
            if (core.shape!=(1,1165) or core.dtype!=np.float32 or not np.isfinite(core).all()
                    or hashlib.sha256(core.tobytes()).hexdigest()!=native_report["initial_cores_sha256"][key]):
                raise ValueError("Recovered pre-action core differs")
            current,state=state_codes(core,fit["layout"]["goals"],fit["expanded"])
            if current.item()!=source:
                raise ValueError("Disagreement in current DG winner")
            logits=model(torch.from_numpy(core),torch.tensor([11]))[0]
            chosen=int(logits.argmax())
            planned=int(tables["planned_action"][state.item(),11])
            outcomes={int(a):r["post"] for a,r in rec["archived"].items()}
            outcomes.update({r["action"]:r["post"] for r in native_report["trials"] if (r["source"],r["repeat"])==(source,repeat)})
            def success(action):
                return None if outcomes[action] is None else outcomes[action]["winner"]==[11]
            result.append(dict(source=source,repeat=repeat,table_state=state.item(),teacher_action=planned,
                               teacher_DG11=success(planned),student_action=chosen,student_DG11=success(chosen),
                               student_logits=logits.tolist()))
    return dict(student_sha256=weights,table_sha256=digest(table_file),source_native_receipt=digest(native/"receipt.json"),
                study="four retrospectively selected histories, single deterministic primitive",starts=result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("native","runtime","replay","output"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(score(args.native,args.runtime,args.replay),indent=2,allow_nan=False)+"\n")

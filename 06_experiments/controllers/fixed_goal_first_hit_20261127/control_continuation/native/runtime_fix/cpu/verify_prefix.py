"""Compare native signature fields after two exact historical and fresh prefix restorations."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys

import torch


BASE=Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127")
TABLE=BASE/"action_model_native_20261130_r1"
HERE=BASE/"native_prefix_isa_20261130_r1"


def comparison(expected, actual):
    fields={}
    if set(expected) != set(actual):
        raise ValueError("Missing signature fields")
    for key in sorted(expected):
        x=torch.as_tensor(expected[key]).detach().cpu()
        y=torch.as_tensor(actual[key]).detach().cpu()
        if x.shape!=y.shape or x.dtype!=y.dtype:
            raise ValueError(f"Signature type changed for {key}")
        delta=(x.double()-y.double()).abs()
        fields[key]=dict(elements=x.numel(),different=int((x!=y).sum()),max_absolute=float(delta.max()),
            expected_sha256=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest(),
            observed_sha256=hashlib.sha256(y.contiguous().numpy().tobytes()).hexdigest())
    return fields


def main(family):
    if family not in ("genoa","milan") or not os.environ.get("SLURM_JOB_ID") or Path.cwd()!=HERE:
        raise ValueError("Require the family-specific allocated NEMO2 qualification")
    spec=importlib.util.spec_from_file_location("frozen_table_worker",TABLE/"worker.py")
    worker=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    engine,plan,_,_=worker.environment()
    seal=engine.authenticated_packet(TABLE/"starts",[worker.digest(TABLE/"files.sha256")])
    bank=torch.load(TABLE/"starts/starts.pt",map_location="cpu",weights_only=True)
    record=dict(family=family,job=os.environ["SLURM_JOB_ID"],node=socket.gethostname(),
        torch=torch.__version__,cpu_capability=torch.backends.cpu.get_cpu_capability(),
        starts_sha256=seal["files"]["starts.pt"],cases=[])
    def callback(api,adapter,evaluator):
        for cohort,source in (("original",0),("fresh",14)):
            start=bank[cohort][source][0]
            before=api["decisions"]()
            obs,state=api["replay"](start["seed"],start["prefix"])
            fields=comparison(start["signature"],api["signature"](obs,state))
            elapsed=api["decisions"]()-before
            if elapsed!=len(start["prefix"]):
                raise ValueError("Prefix action count differs")
            record["cases"].append(dict(cohort=cohort,source=source,repeat=0,seed=start["seed"],
                decisions=elapsed,fields=fields,exact=all(v["different"]==0 for v in fields.values())))
        engine.gate_state(api,adapter,evaluator,plan)
    engine.native(TABLE,plan,callback)
    with (HERE/(family+".json")).open("x") as f:
        json.dump(record,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main(sys.argv[1])

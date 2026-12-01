"""Fresh C05 reset intervention with the frozen native engine and three DG4 readouts."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PREVIOUS = BASE / "independent_planner_64_20261130_r1"
STUDENT = BASE / "action_model_distilled_native_20261130_r1"
SOURCES = tuple(s for s in range(16) if s != 4)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def trials(b):
    if b not in range(120):
        raise ValueError("Block outside prospective panel")
    previous = module("independent_worker", PREVIOUS/"worker.py")
    # Keep the canonical signed table, loader and model checks in a separate folder per reset.
    if previous.TABLE != BASE/"action_model_native_20261130_r1":
        raise ValueError("Unexpected table release")
    previous.HERE = HERE / f"group_{b//64}"
    previous.HERE.mkdir(exist_ok=True)
    table = previous.load(b%64)
    engine, plan, report, _ = table.environment()
    work = table.WORK
    source = SOURCES[b%15]
    option = json.loads((HERE/"design.json").read_text())
    binding = [table.digest(HERE/"release.sha256"), option["policy_sha256"], b, source]
    import hpc_runs.first_hit_control as package
    helper=BASE/"native_student_certificate_20261130_r1/usercustomize.py"
    if table.digest(helper)!="c26e7efa26ab2275153fe188534add5734326e980b2965d850458b71a19f76ba":
        raise ValueError("Unexpected fit-era certificate helper")
    module("student_certificate",helper).install()
    package.__path__.insert(0, str(STUDENT/"overlay"))
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable
    student = module("sealed_student",STUDENT/"worker.py")
    if (table.digest(STUDENT/"files.sha256") != "242cd41bddb04d8aff24b8b99e8a17a6c5f17067e7f33b21c30fb6b2401e5c2e"
            or table.digest(work/"policy.npz") != option["policy_sha256"]):
        raise ValueError("Student or teacher provenance mismatch")
    subprocess.run(["sha256sum","--quiet","-c","files.sha256"],cwd=STUDENT,check=True)
    def callback(api, adapter, evaluator):
        seal = work/"fresh_start"
        if not seal.exists():
            scans = []
            start = None
            single = dict(plan, config=dict(plan["config"],repeats=1))
            for seed in range(88000+16*b,88016+16*b):
                found, _, steps = engine.scan_seed(api,adapter,evaluator,single,{source:[]},seed,[])
                scans.append([seed,steps])
                if source in found:
                    start = found[source]
                    break
            with engine.packet(seal) as tmp:
                torch.save(start,tmp/"start.pt")
                engine.write(tmp/"receipt.json",dict(binding=binding,scans=scans,files={"start.pt":table.digest(tmp/"start.pt")}))
        engine.authenticated_packet(seal,binding)
        start = torch.load(seal/"start.pt",weights_only=True,map_location="cpu")
        start_hash = table.digest(seal/"receipt.json")
        with np.load(work/"policy.npz") as fit:
            planned, direct = fit["planned_action"], fit["one_step_action"]
        patch = planned.copy()
        cell = option["single"]
        if patch[cell["state"],4] != cell["old"]:
            raise ValueError("Single-entry parent differs")
        patch[cell["state"],4] = cell["direct"]
        def actor(actions, blind=False):
            return ActionTable(actions,GoalLayout(**report["layout"]),report["expanded"],report["actions"],blind=blind).eval()
        models = dict(planned=actor(planned),blind=actor(planned,True),single=actor(patch),direct=actor(direct))
        replay = BASE/"main_r1/replay"
        models["distilled"] = student.student(api["actor"],replay,table.read(replay/"metadata.json"),
                                             table.read(STUDENT/"native.json"),Path(plan["source_root"]))
        compact = []
        for policy, model in models.items():
            for cmd in (range(16) if policy=="planned" else [4]):
                key = [*binding,start_hash,policy,cmd]
                dest = work/"results"/f"{policy}_{cmd}"
                if not dest.exists():
                    row = dict(block=b,source=source,policy=policy,command=cmd,issued=start is not None,seed=None)
                    path = None
                    if start is not None:
                        before = api["decisions"]()
                        rows=evaluator.execute_trial(api,model,policy="first_hit",start=start,command=cmd,
                                                     targets=list(range(16)),horizon=256)
                        data=sorted(rows,key=lambda x:x["target"])
                        path=data[cmd]
                        if (not path["exact_start_verified"] or [r["target"] for r in data]!=list(range(16))
                                or api["decisions"]()-before!=len(start["prefix"])+path["elapsed"]):
                            raise ValueError("Incomplete or unmatched command")
                        row.update(seed=start["seed"],elapsed=path["elapsed"],censored=path["censored"],
                                   times=[r["hit_time"] for r in data])
                        engine.gate_state(api,adapter,evaluator,plan)
                    with engine.packet(dest) as tmp:
                        engine.write(tmp/"compact.json",row)
                        engine.write(tmp/"trajectory.json",path)
                        engine.write(tmp/"receipt.json",dict(binding=key,files={n:table.digest(tmp/n)
                                                     for n in ("compact.json","trajectory.json")}))
                engine.authenticated_packet(dest,key)
                compact.append(table.read(dest/"compact.json"))
        temp=work/"complete.tmp"
        engine.write(temp,compact)
        temp.replace(work/"complete.json")
    with engine.lock(work,"dg4"):
        engine.native(work,plan,callback)


if __name__=="__main__":
    for block in sys.argv[1:]:
        trials(int(block))

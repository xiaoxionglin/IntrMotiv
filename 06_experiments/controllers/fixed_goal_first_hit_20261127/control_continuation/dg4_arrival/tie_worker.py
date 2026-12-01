"""Run complementary tie/strict ablations on the already certified prospective starts."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from worker import HERE, BASE, PREVIOUS, SOURCES, module


def run(b):
    previous=module("prior",PREVIOUS/"worker.py")
    previous.HERE=HERE/f"group_{b//64}"
    table=previous.load(b%64)
    engine,plan,report,_=table.environment()
    work=table.WORK
    source=SOURCES[b%15]
    spec=json.loads((HERE/"ties.json").read_text())
    seal=work/"fresh_start"
    engine.authenticated_packet(seal,[table.digest(HERE/"release.sha256"),spec["parent_sha256"],b,source])
    if not (work/"complete.json").exists() or spec["parent_sha256"]!=table.digest(work/"policy.npz"):
        raise ValueError("Parent block incomplete or changed")
    start=torch.load(seal/"start.pt",weights_only=True,map_location="cpu")
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    with np.load(work/"policy.npz") as data:
        original,direct=data["planned_action"],data["one_step_action"]
    def callback(api,adapter,evaluator):
        output=[]
        for p in ("strict","ties"):
            key=[table.digest(HERE/"tie.sha256"),spec["parent_sha256"],b,source,table.digest(seal/"receipt.json"),p,4]
            dest=work/"results"/f"{p}_4"
            if not dest.exists():
                row=dict(block=b,source=source,policy=p,command=4,issued=start is not None,seed=None)
                path=None
                if start is not None:
                    actions=original.copy()
                    actions[spec[p],4]=direct[spec[p],4]
                    net=ActionTable(actions,GoalLayout(**report["layout"]),report["expanded"],5).eval()
                    before=api["decisions"]()
                    rows=evaluator.execute_trial(api,net,policy="first_hit",start=start,command=4,targets=list(range(16)),horizon=256)
                    rows.sort(key=lambda r:r["target"])
                    path=rows[4]
                    if (not path["exact_start_verified"] or [r["target"] for r in rows]!=list(range(16))
                            or api["decisions"]()-before!=len(start["prefix"])+path["elapsed"]):
                        raise ValueError("Ablation command failed to reproduce its start")
                    row.update(seed=start["seed"],elapsed=path["elapsed"],censored=path["censored"],times=[r["hit_time"] for r in rows])
                    engine.gate_state(api,adapter,evaluator,plan)
                with engine.packet(dest) as tmp:
                    engine.write(tmp/"compact.json",row)
                    engine.write(tmp/"trajectory.json",path)
                    engine.write(tmp/"receipt.json",dict(binding=key,files={n:table.digest(tmp/n) for n in ("compact.json","trajectory.json")}))
            engine.authenticated_packet(dest,key)
            output.append(table.read(dest/"compact.json"))
        tmp=work/"tie.tmp"
        engine.write(tmp,output)
        tmp.replace(work/"tie.json")
    with engine.lock(work,"ties"):
        engine.native(work,plan,callback)


if __name__=="__main__":
    for block in sys.argv[1:]:
        run(int(block))

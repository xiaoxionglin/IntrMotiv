"""Reissue five DG4 counterfactuals on the original issue's 60 signed starts."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from worker import HERE,BASE,PREVIOUS,STUDENT,module


def run(b):
    previous=module("prior",PREVIOUS/"worker.py")
    previous.HERE=HERE/"same_starts"
    previous.HERE.mkdir(exist_ok=True)
    table=previous.load(b)
    work=table.WORK
    engine,plan,report,_=table.environment()
    import hpc_runs.first_hit_control as package
    package.__path__.insert(0,str(STUDENT/"overlay"))
    helper=BASE/"native_student_certificate_20261130_r1/usercustomize.py"
    if table.digest(helper)!="c26e7efa26ab2275153fe188534add5734326e980b2965d850458b71a19f76ba":raise ValueError("Wrong student certificate")
    module("student_certificate",helper).install()
    from hpc_runs.first_hit_control.randomized_action_adapter import ActionTable
    from hpc_runs.first_hit_control.runtime_adapter import GoalLayout
    student=module("sealed_student",STUDENT/"worker.py")
    seal=PREVIOUS/f"block_{b:02}"/"starts"
    engine.authenticated_packet(seal,[previous.SIGNED])
    source=b%16
    if source==4:raise ValueError("Initially satisfied DG4")
    start=torch.load(seal/"starts.pt",weights_only=True,map_location="cpu")["fresh"][source][0]
    with np.load(work/"policy.npz") as fit: parent,direct=fit["planned_action"],fit["one_step_action"]
    split=table.read(HERE/"ties.json")
    cell=table.read(HERE/"design.json")["single"]["state"]
    weights=table.digest(STUDENT/student.NAME)
    if table.digest(work/"policy.npz")!=split["parent_sha256"] or weights!="8554fd46fdf3354d57b6d00ff10482d874ad19e6e52f6dd8297a9a943e39f32c":
        raise ValueError("Wrong policy")
    def callback(api,adapter,evaluator):
        out=[]
        for p in ("single","strict","ties","direct","distilled"):
            dest=work/"results"/p
            binding=[table.digest(HERE/"revisit.sha256"),split["parent_sha256"],weights,table.digest(seal/"receipt.json"),b,p,4]
            if not dest.exists():
                if p=="distilled":
                    replay=BASE/"main_r1/replay"
                    net=student.student(api["actor"],replay,table.read(replay/"metadata.json"),table.read(STUDENT/"native.json"),Path(plan["source_root"]))
                else:
                    states={"single":[cell],"strict":split["strict"],"ties":split["ties"],"direct":range(len(parent))}[p]
                    actions=parent.copy()
                    actions[states,4]=direct[states,4]
                    net=ActionTable(actions,GoalLayout(**report["layout"]),report["expanded"],5).eval()
                before=api["decisions"]()
                rows=evaluator.execute_trial(api,net,policy="first_hit",start=start,command=4,targets=list(range(16)),horizon=256)
                rows.sort(key=lambda r:r["target"])
                own=rows[4]
                if (not own["exact_start_verified"] or own["prefix_seed"]!=start["seed"]
                        or [r["target"] for r in rows]!=list(range(16))
                        or api["decisions"]()-before!=len(start["prefix"])+own["elapsed"]):
                    raise ValueError("Unmatched original query")
                engine.gate_state(api,adapter,evaluator,plan)
                compact=dict(block=b,source=source,seed=start["seed"],command=4,policy=p,issued=True,
                             elapsed=own["elapsed"],censored=own["censored"],times=[r["hit_time"] for r in rows])
                with engine.packet(dest) as tmp:
                    engine.write(tmp/"compact.json",compact)
                    engine.write(tmp/"trajectory.json",own)
                    engine.write(tmp/"receipt.json",dict(binding=binding,files={n:table.digest(tmp/n) for n in ("compact.json","trajectory.json")}))
            engine.authenticated_packet(dest,binding)
            out.append(table.read(dest/"compact.json"))
        tmp=work/"revisit.tmp"
        engine.write(tmp,out)
        tmp.replace(work/"revisit.json")
    with engine.lock(work,"revisit"):
        engine.native(work,plan,callback)


if __name__=="__main__":
    for block in sys.argv[1:]:
        run(int(block))

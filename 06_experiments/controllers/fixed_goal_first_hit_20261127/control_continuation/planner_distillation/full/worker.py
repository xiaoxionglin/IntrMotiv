"""Fill previously unexecuted student commands; optionally recover missing blind packets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import torch

from contract import COHORTS, FULL, GOALS, PILOT, TABLE, WEIGHTS, check_gate, digest, imported, imported_pilot, read


def group(cohort, source, repeat, first, *, blind):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("DMLab requires an allocated compute node")
    if read(FULL/"gate.json") != check_gate():
        raise ValueError("Pilot gate or starts changed after registration")
    if imported_pilot(cohort,source,repeat):
        raise ValueError("These student and blind commands have sealed pilot packets")
    teacher = imported("frozen_table_worker", TABLE/"worker.py")
    if blind:
        # Canonical teacher lock, packet verification and incremental write semantics.
        teacher.command_group(cohort,source,repeat,"blind",first)
        return
    student = imported("frozen_student_worker", PILOT/"worker.py")
    engine, plan, _, _ = teacher.environment()
    import hpc_runs.first_hit_control as package
    package.__path__.insert(0,str(PILOT/"overlay"))
    seal = TABLE/"starts"
    engine.authenticated_packet(seal,[digest(TABLE/"files.sha256")])
    panel = torch.load(seal/"starts.pt",weights_only=True,map_location="cpu")[cohort][source]
    start = panel[repeat] if repeat < len(panel) else None
    if start and (start["source"],start["repeat"]) != (source,repeat):
        raise ValueError("Sealed start has different identity")
    base = [digest(seal/"receipt.json"),WEIGHTS,cohort,source,repeat,"distilled"]
    replay = teacher.BASE/"main_r1/replay"
    with engine.lock(FULL,f"{cohort}_{source}_{repeat}_{first}"):
        pending = {}
        for c in range(first,first+8):
            path = FULL/"packets"/cohort/f"s{source}_r{repeat}"/"distilled"/str(c)
            if path.exists():
                engine.authenticated_packet(path,[*base,c])
            else:
                pending[c] = path
        if not pending:
            return
        def callback(api, original, evaluator):
            net = (student.student(api["actor"],replay,read(replay/"metadata.json"),read(PILOT/"native.json"),
                                  Path(plan["source_root"])) if start else None)
            for c,path in pending.items():
                key = (source,repeat,"distilled",c)
                if start:
                    before = api["decisions"]()
                    rows = evaluator.execute_trial(api,net,policy="first_hit",start=start,command=c,targets=list(GOALS),horizon=256)
                    decisions = api["decisions"]()-before
                    own = next(row for row in rows if row["commanded"])
                    if len(rows)!=16 or decisions!=len(start["prefix"])+own["elapsed"]:
                        raise ValueError("Student decision totals differ")
                    engine.gate_state(api,original,evaluator,plan)
                else:
                    rows, decisions = engine.missing_rows(key,list(GOALS)),0
                for row in rows:
                    row.update(policy="distilled",cohort=cohort)
                    if row.get("trajectory_id"):
                        row["trajectory_id"] = f"{cohort}:distilled:" + row["trajectory_id"]
                with engine.packet(path) as temp:
                    (temp/"trials.jsonl").write_text("".join(json.dumps(row,allow_nan=False)+"\n" for row in rows))
                    engine.write(temp/"receipt.json",dict(binding=[*base,c],decisions=decisions,
                                                        files={"trials.jsonl":digest(temp/"trials.jsonl")}))
        if start:
            engine.native(TABLE,plan,callback)
        else:
            callback(None,None,None)


def execute(cohort,source):
    calls = []
    for repeat in range(3):
        if imported_pilot(cohort,source,repeat):
            continue
        for first in (0,8):
            calls.append([sys.executable,__file__,cohort,str(source),"--repeat",str(repeat),"--first",str(first)])
            blind_dir = TABLE/"packets"/cohort/f"s{source}_r{repeat}"/"blind"
            if not all((blind_dir/str(c)/"receipt.json").is_file() for c in range(first,first+8)):
                calls.append([*calls[-1],"--blind"])
    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(lambda cmd:subprocess.run(cmd,check=True),calls))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort",choices=COHORTS)
    p.add_argument("source",type=int,choices=GOALS)
    p.add_argument("--repeat",type=int,choices=range(3))
    p.add_argument("--first",type=int,choices=(0,8))
    p.add_argument("--blind",action="store_true")
    a=p.parse_args()
    if a.repeat is None:
        execute(a.cohort,a.source)
    else:
        group(a.cohort,a.source,a.repeat,a.first,blind=a.blind)

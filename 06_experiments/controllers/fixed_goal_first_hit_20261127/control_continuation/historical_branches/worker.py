"""Replay four fixed native C05 histories and exactly one preselected primitive per branch."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
BASE = Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127")
RELEASE = BASE/"historical_dg11_primitive_20261130_r1"
ENGINE = BASE/"command_recovery_v2_s13_s14"
CONTROLS = {(4,0):3, (4,1):0, (14,0):4, (14,2):0}


def digest(path):
    with Path(path).open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def command():
    return ["sbatch", "--parsable", "--partition=cpu", "--ntasks=1", "--cpus-per-task=2",
            "--mem=12G", "--time=00:45:00", "--job-name=dg11_primitive_history",
            f"--chdir={RELEASE}", f"--output={RELEASE}/slurm/%j.out", f"--error={RELEASE}/slurm/%j.err",
            str(RELEASE/"run.sh")]


def sample(row):
    return dict(pose=row["position"]+row["rotation"], dg=row["dg"], winner=row["winner"])


class Primitive:
    """The readout always returns the one registered action, ignoring all observation values."""
    def __init__(self, layout, action):
        self.layout, self.action = layout, action

    def __call__(self, core, ids, remaining):
        logits = core.new_zeros((1,5))
        logits[0,self.action] = 1
        return logits


def verify(row, rec, action, positive):
    if (not row["exact_start_verified"] or row["prefix_seed"] != rec["seed"] or row["prefix_actions"] != rec["prefix"]
            or row["executed_actions"] != [action] or row["elapsed"] != 1 or row["command"] != 11
            or row["source"] != rec["source"] or row["repeat"] != rec["repeat"]
            or sample(row["trajectory"][0]) != rec["initial"]):
        raise ValueError("Initial signature, processed DG/pose, target or forced action mismatch")
    boundary = row["physical_done"]
    if row["successor_unknown"] != boundary or len(row["trajectory"]) != (1 if boundary else 2):
        raise ValueError("Physical terminal or successor observation is inconsistent")
    post = None if boundary else sample(row["trajectory"][1])
    if positive and (post != rec["archived"][str(action)]["post"] or post["winner"] != [11]):
        raise ValueError("Historical positive control failed exact post-action DG and pose replication")
    return dict(source=rec["source"],repeat=rec["repeat"],action=action,positive_control=positive,
                seed=rec["seed"],prefix_decisions=len(rec["prefix"]),start_signature_sha256=rec["signature_sha256"],
                initial=rec["initial"],physical_done=boundary,post=post)


def classify(registered, rows):
    expected={(s,r,a) for (s,r),c in CONTROLS.items() for a in (c,1,2)}
    if len(rows)!=12 or {(v["source"],v["repeat"],v["action"]) for v in rows}!=expected:
        raise ValueError("Incomplete or duplicate physical branches")
    outcomes={}
    for rec in registered:
        key=rec["source"],rec["repeat"]
        winners={int(a):o["post"]["winner"] for a,o in rec["archived"].items()}
        for item in rows:
            if (item["source"],item["repeat"])==key:
                a=item["action"]
                if a==CONTROLS[key] and (not item["positive_control"] or item["post"]!=rec["archived"][str(a)]["post"]):
                    raise ValueError("Attempted to score before exact control qualification")
                winners[a]=None if item["post"] is None else item["post"]["winner"]
        if set(winners)!=set(range(5)):
            raise ValueError("Incomplete five-action panel")
        outcomes[key]=winners
    results=[]
    for source, repeats in ((4,[0,1]),(14,[0,2])):
        pair=[outcomes[source,r] for r in repeats]
        hits=[[a for a in range(5) if row[a]==[11]] for row in pair]
        common=sorted(set(hits[0])&set(hits[1]))
        undecided=[a for a in range(5) if a not in common and all(row[a] in (None,[11]) for row in pair)]
        verdict="common_action_observed" if common else "unknown_physical_successor" if undecided else "different_actions_required"
        results.append(dict(source=source,repeats=repeats,actions_reaching_DG11=hits,common_actions=common,
                            possible_common_unknown=undecided,verdict=verdict))
    return results


def run():
    import numpy as np
    import torch
    read=lambda path:json.loads(path.read_text())
    if HERE!=RELEASE or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Requires the separate allocated native workspace")
    subprocess.run(["sha256sum","--quiet","-c","files.sha256"],check=True,cwd=HERE)
    inputs=read(HERE/"inputs.json")
    if digest(ENGINE/"adapter.py")!=inputs["engine_sha256"] or digest(ENGINE/"work/plan.json")!=inputs["engine_plan_sha256"]:
        raise ValueError("Original native engine or anchor plan changed")
    spec=importlib.util.spec_from_file_location("historical_branch_engine",ENGINE/"adapter.py")
    engine=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    plan=engine.checked_plan(ENGINE/"work")
    manifest=read(Path(plan["reference"])/"pre_run_manifest.json")
    original_config=Path(plan["run_dir"])/"config.json"
    if manifest["source_checkpoint_sha256"]!=inputs["donor_checkpoint"] or digest(original_config)!=inputs["donor_config"]:
        raise ValueError("Source actor or timing configuration changed")
    config=dict(read(original_config), **dict(manifest["evaluation_overrides"],dmlab_level_cache_path=str(HERE/"cache")))
    if config["env_frameskip"]!=8:
        raise ValueError("Unexpected donor frame repeat")
    registered=inputs["starts"]
    if [(r["source"],r["repeat"],r["positive_action"]) for r in registered]!=[(*k,a) for k,a in CONTROLS.items()]:
        raise ValueError("Unexpected preselected start or control")
    binding=[digest(HERE/"files.sha256"),inputs["engine_plan_sha256"],inputs["donor_checkpoint"]]
    with engine.lock(HERE,"four_starts"):
        output=HERE/"result"
        if output.exists():
            engine.authenticated_packet(output,binding)
            return
        loader=HERE/"loader/config.json"
        loader.parent.mkdir(exist_ok=True)
        if loader.exists() and read(loader)!=config:
            raise ValueError("Loader differs from the original qualified configuration")
        if not loader.exists():
            engine.write(loader, config)
        starts={}
        for rec in registered:
            original=Path(rec["matched_starts_path"])
            if digest(original)!=rec["matched_starts_sha256"]:
                raise ValueError("Original matched histories changed")
            start=torch.load(original,map_location="cpu",weights_only=True)[rec["source"]][rec["repeat"]]
            if any(start[k]!=rec[k] for k in ("seed","prefix","source","repeat")):
                raise ValueError("Different original history at the registered index")
            starts[rec["source"],rec["repeat"]]=start
        rows=[]
        cores={}
        def callback(api,adapter,evaluator):
            for positive in (True,False):
                for rec in registered:
                    start=starts[rec["source"],rec["repeat"]]
                    for action in ([rec["positive_action"]] if positive else [1,2]):
                        before=api["decisions"]()
                        forced=Primitive(adapter.layout,action)
                        observed=[]
                        def encode(*args,**kwargs):
                            result=api["encode"](*args,**kwargs)
                            if not observed:
                                # The original core, before fixed_goal_input and before the first primitive.
                                observed.append(result[1].detach().cpu().numpy().copy())
                            return result
                        observed_api=dict(api,encode=encode)
                        [row]=evaluator.execute_trial(observed_api,forced,policy="first_hit",start=start,command=11,targets=[11],horizon=1)
                        key=f"s{rec['source']}_r{rec['repeat']}"
                        core=observed[0]
                        if (core.shape!=(1,1165) or core.dtype!=np.float32 or not np.isfinite(core).all()
                                or cores.setdefault(key,core).tobytes()!=core.tobytes()):
                            raise ValueError("Initial original core failed exact reproduction")
                        if api["decisions"]()-before!=len(start["prefix"])+1:
                            raise ValueError("Unexpected physical decision budget")
                        rows.append(verify(row,rec,action,positive))
            engine.gate_state(api,adapter,evaluator,plan)
        engine.native(HERE,plan,callback)
        results=dict(qualified=True,job=os.environ["SLURM_JOB_ID"],binding=binding,
                     original_config_sha256=digest(original_config),env_frameskip=config["env_frameskip"],
                     branch_decisions=len(rows),prefix_decisions=sum(v["prefix_decisions"] for v in rows),
                     controls=sum(v["positive_control"] for v in rows),pairs=classify(registered,rows),trials=rows,
                     initial_cores_sha256={key:hashlib.sha256(value.tobytes()).hexdigest() for key,value in cores.items()})
        with engine.packet(output) as tmp:
            np.savez_compressed(tmp/"initial_cores.npz",**cores)
            engine.write(tmp/"results.json",results)
            engine.write(tmp/"receipt.json",dict(binding=binding,files={p.name:digest(p) for p in tmp.iterdir()}))


if __name__=="__main__":
    if sys.argv[1:]==["--run"]:
        run()
    elif not sys.argv[1:]:
        print(json.dumps(command(),indent=2))
    else:
        raise SystemExit("Print the reviewed command without arguments, or execute --run inside its allocation")

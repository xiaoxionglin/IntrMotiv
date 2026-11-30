"""Run independent start discovery, using the original signed table worker for every command."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "action_model_native_20261130_r1"
SIGNED = "178e63c4daa5928cf019b56ab6c9832d6487b8d1c056259ec5aafee2e6b8b576"
POLICIES = ("planned", "blind")


def load(block):
    from hashlib import sha256
    if not 0 <= block < 64 or sha256((TABLE/"files.sha256").read_bytes()).hexdigest() != SIGNED:
        raise ValueError("Wrong block or frozen table release")
    folder = HERE/f"block_{block:02}"
    folder.mkdir(exist_ok=True)
    names = {line.split("  ")[1].split("/")[0] for line in (TABLE/"files.sha256").read_text().splitlines()}
    for name in names | {"files.sha256"}:
        link = folder/name
        if not link.exists():
            link.symlink_to(TABLE/name)
        if link.resolve() != (TABLE/name).resolve():
            raise ValueError("Block points to another native source")
    loader = folder/"loader/config.json"
    config = dict(json.loads((TABLE/"loader/config.json").read_text()),dmlab_level_cache_path=str(folder/"cache"))
    if not loader.exists():
        loader.parent.mkdir(exist_ok=True)
        loader.write_text(json.dumps(config))
    if json.loads(loader.read_text()) != config:
        raise ValueError("Loader mismatch")
    module = importlib.util.spec_from_file_location("sealed_table",TABLE/"worker.py")
    table = importlib.util.module_from_spec(module)
    module.loader.exec_module(table)
    table.WORK = folder
    return table


def discover(table, block):
    import torch
    engine, plan, _, _ = table.environment()
    source = block % 16
    dest = table.WORK/"starts"
    with engine.lock(table.WORK,"discover"):
        if dest.exists():
            engine.authenticated_packet(dest,[SIGNED])
            return
        panel = {source: []}
        scanned = []
        def visit(api, adapter, evaluator):
            single = dict(plan,config=dict(plan["config"],repeats=1))
            for seed in range(71000+16*block,71000+16*(block+1)):
                found, _, n = engine.scan_seed(api,adapter,evaluator,single,panel,seed,[])
                scanned.append([seed,n])
                if source in found:
                    panel[source].append(found[source])
                    break
        engine.native(table.WORK,plan,visit)
        with engine.packet(dest) as tmp:
            torch.save({"fresh":panel},tmp/"starts.pt")
            engine.write(tmp/"receipt.json",dict(binding=[SIGNED],block=block,source=source,
                seeds=scanned,found=bool(panel[source]),files={"starts.pt":table.digest(tmp/"starts.pt")}))


def run(block):
    table=load(block)
    discover(table,block)
    def invoke(group):
        policy, first = group
        subprocess.run([sys.executable,__file__,str(block),"--group",policy,str(first)],check=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(invoke,[(p,f) for p in POLICIES for f in (0,8)]))
    sys.path[:0]=[str(HERE/"metrics"),str(TABLE)]
    from metrics_v2 import blind_prefixes
    outputs=[]
    for policy in POLICIES:
        paths=[]
        for command in range(16):
            directory=table.block_path("fresh",block%16,0,policy,command)
            receipt=table.read(directory/"receipt.json")
            file=directory/"trials.jsonl"
            if receipt["binding"] != [table.digest(table.WORK/"starts/receipt.json"),table.digest(TABLE/"policy.npz"),
                                     "fresh",block%16,0,policy,command] or receipt["files"]!={"trials.jsonl":table.digest(file)}:
                raise ValueError("Command not bound to the signed start and table")
            rows=sorted((json.loads(l) for l in file.read_text().splitlines()),key=lambda r:r["target"])
            if [r["target"] for r in rows]!=list(range(16)):
                raise ValueError("Incomplete target outcomes")
            own=rows[command]
            if own["issued"]:
                paths.append(own)
                if not own["exact_start_verified"]:raise ValueError("Start mismatch")
            outputs.append(dict(block=block,source=block%16,policy=policy,command=command,
                 issued=own["issued"],seed=own.get("prefix_seed"),elapsed=own.get("elapsed"),
                 censored=own.get("censored"),times=[r.get("hit_time") for r in rows]))
        if policy=="blind" and paths:
            check=blind_prefixes(paths)
            if not (check["issued_commands"]==16 and check["same_actions"] and check["same_pose_and_dg"]):
                raise ValueError("Inconsistent blind control")
    tmp=table.WORK/"outcomes.tmp"
    tmp.write_text(json.dumps(outputs))
    tmp.replace(table.WORK/"outcomes.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("block",type=int)
    p.add_argument("--group",nargs=2)
    a=p.parse_args()
    if a.group:
        t=load(a.block)
        t.command_group("fresh",a.block%16,0,a.group[0],int(a.group[1]))
    else:
        run(a.block)

"""Extend a bank only where independent reward-free tapes still lack a route."""
from pathlib import Path
import json
import sys
import numpy as np
from design import MOVES
from fit import digest
from experiment import load as original_bank
from routes import Anchor

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"branch_exploration_20261201_r1"
LIMIT = 12


def stream(block, identifier):
    approach,tape = divmod(identifier,LIMIT)
    rng = np.random.default_rng([261204,block,approach,tape])
    suffix = rng.integers(MOVES,size=255)
    if tape % 2:
        redraw = rng.random(255)<0.25
        for i in range(1,len(suffix)):
            if not redraw[i]:
                suffix[i] = suffix[i-1]
    return np.concatenate(([approach],suffix))


def coverage():
    return json.loads((HERE/"coverage.json").read_bytes())


def extra(block, identifier):
    path = HERE/"tapes"/f"{block}_{identifier}"
    seal = json.loads((path/"receipt.json").read_bytes())
    start = HERE.parent/f"independent_planner_64_20261130_r1/block_{block:02}/starts/receipt.json"
    sha = digest(path/"tape.npz")
    if seal != dict(binding=[digest(HERE/"release.sha256"),digest(start),block,identifier],files={"tape.npz":sha}):
        raise ValueError("Invalid supplemental tape")
    with np.load(path/"tape.npz") as data:
        row={k:data[k] for k in ("actions","winner","key")}
    n = len(row["actions"])
    if n < 2 or not np.array_equal(row["actions"],stream(block,identifier)[:n]) or len(row["winner"])!=n+1 or len(row["key"])!=n+1:
        raise ValueError("Supplemental exploration departed from its registered action schedule")
    return row,sha


def supplements(collect):
    from discover import run
    packets, hashes = [], []
    for row in coverage():
        missing = set(row["pooled_missing"])
        for t in range(LIMIT):
            if not missing:
                break
            block,approach = row["block"],row["action"]
            key = approach*LIMIT+t
            if collect:
                run(block,[key],action_stream=stream)
            packet,sha = extra(block,key)
            if bytes(packet["key"][1]).hex()!=row["origin"] or int(packet["winner"][1])!=row["source"]:
                raise ValueError("Supplemental tape began from another approach")
            missing.difference_update(packet["winner"][2:].tolist())
            packets.append(packet)
            hashes.append(sha)
    return packets,hashes


def make_bank(packets):
    bank={}
    for p in packets:
        key=(bytes(p["key"][0]),int(p["actions"][0]),bytes(p["key"][1]))
        winner=int(p["winner"][1])
        anchor=bank.setdefault(key,Anchor(winner))
        if anchor.source!=winner:
            raise ValueError("Unstable initial winner")
        anchor.observe(p["actions"][1:],p["winner"][2:])
    return bank


def prepared(root,mode,block,previous):
    if mode!="complete":
        raise ValueError(mode)
    banks, seals=[],[]
    for scheme in ("balanced","uniform"):
        packets,hashes=original_bank(BASE,scheme,block,previous)
        banks.append(make_bank(packets))
        seals.append(hashes)
    additional,hashes=supplements(False)
    banks.append(make_bank(additional))
    seals.append(hashes)
    merged={}
    for bank in banks:
        for key,anchor in bank.items():
            if key not in merged:
                merged[key]=anchor
            else:
                first=merged[key]
                if first.source!=anchor.source:
                    raise ValueError("Conflicting source across banks")
                for goal,route in anchor.routes.items():
                    first.routes.setdefault(goal,route)
    return merged,seals


if __name__=="__main__":
    if sys.argv[1]=="collect":
        supplements(True)
    else:
        import worker
        worker.run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),list(map(int,sys.argv[4:])),
                   prepared_bank=prepared)

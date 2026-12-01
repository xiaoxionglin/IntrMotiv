"""Audit bank coverage, all native commands, the independent atlas, and Slurm receipts."""
from pathlib import Path
import json
import sys
from design import BLOCKS, MOVES, POLICIES
from experiment import load
from export import collect


def run(root):
    hashes, coverage = {}, {}
    for mode in POLICIES:
        packets, hashes[mode] = load(root, mode, BLOCKS[0], 0)
        if mode == "blind":
            continue
        coverage[mode] = {}
        for index, block in enumerate(BLOCKS):
            parent = packets[index*10:(index+1)*10]
            coverage[mode][block] = [
                dict(tapes=sum(int(p["actions"][0] == action) for p in parent),
                     observed=sum(len(p["actions"]) for p in parent if p["actions"][0]==action))
                for action in range(MOVES)]
    result = collect(root, policy_hashes=hashes, actions=range(MOVES))
    result["coverage"] = coverage
    return result


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])),allow_nan=False,separators=(",",":")))

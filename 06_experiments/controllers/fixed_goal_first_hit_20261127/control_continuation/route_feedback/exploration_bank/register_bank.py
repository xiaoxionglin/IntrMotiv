"""Render a complete matched bank comparison from its frozen panel declaration."""
from argparse import ArgumentParser
import json
from pathlib import Path
from submit import submit

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument("--submit",action="store_true")
    panel=json.loads((HERE/"panel.json").read_bytes())
    first=panel["first_block"]
    pilot=(panel["modes"][0],first,[4])
    jobs=[pilot]
    for mode in panel["modes"]:
        for block in range(first,first+16):
            goals=[g for g in range(16) if (mode,block,[g])!=pilot]
            jobs.extend((mode,block,goals[i:i+4]) for i in range(0,len(goals),4))
    if sum(len(goals) for _,_,goals in jobs)!=256*len(panel["modes"]):
        raise ValueError("Incomplete panel")
    submit(parser.parse_args().submit,jobs=jobs,root=HERE,job_prefix="dg_bank")

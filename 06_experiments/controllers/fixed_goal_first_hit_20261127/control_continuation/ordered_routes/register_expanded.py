"""Qualify one noninitial native query, then run all other matched commands once."""
import argparse
from pathlib import Path
from submit import submit

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--submit",action="store_true")
    pilot=("ordered",16,[4])
    jobs=[pilot]
    for kind in ("ordered","shortest","blind"):
        for b in range(16,32):
            goals=[g for g in range(16) if (kind,b,[g])!=pilot]
            jobs.extend((kind,b,goals[i:i+4]) for i in range(0,len(goals),4))
    if not (len({(k,b,g) for k,b,gs in jobs for g in gs}) == sum(len(gs) for k,b,gs in jobs) == 768):
        raise ValueError("Incomplete panel")
    submit(parser.parse_args().submit,jobs=jobs,root=Path(__file__).resolve().parent,job_prefix="dg_transfer")

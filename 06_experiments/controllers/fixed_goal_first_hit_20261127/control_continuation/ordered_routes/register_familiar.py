"""Re-use identical signed native paths and run every changed selection once."""
import argparse
import gzip
import json
from pathlib import Path
from submit import submit

HERE = Path(__file__).resolve().parent

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    records = json.loads(gzip.decompress((HERE/"familiar.json.gz").read_bytes()))["records"]
    changed = [(r["block"],r["goal"]) for r in records if r["shortest"][2]!=r["ordered"][2]]
    if not changed or len(changed)!=len(set(changed)):
        raise ValueError("Invalid changed route set")
    first = changed[0]
    jobs = [("ordered",first[0],[first[1]])]
    for b in sorted({b for b,g in changed}):
        goals = [g for block,g in changed[1:] if block==b]
        jobs.extend(("ordered",b,goals[i:i+4]) for i in range(0,len(goals),4))
    submit(parser.parse_args().submit,jobs=jobs,root=HERE,job_prefix="dg_familiar_order")

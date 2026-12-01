from argparse import ArgumentParser
from pathlib import Path
from submit import submit

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    jobs = [("ordered", 0, [4])]
    for block in (0,5,10,15):
        goals = [g for g in range(16) if (block,g)!=(0,4)]
        jobs.extend(("ordered", block, goals[i:i+4]) for i in range(0,len(goals),4))
    submit(parser.parse_args().submit, jobs=jobs, root=Path(__file__).resolve().parent, job_prefix="dg_route_order")

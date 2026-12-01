"""Run all requests with feedback and instrument only the original DG4 paths."""
from argparse import ArgumentParser
from pathlib import Path
from submit import submit


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    jobs = [("repair",17,[4])]
    for block in range(16,32):
        goals = [g for g in range(16) if (block,g)!=(17,4)]
        jobs.extend(("repair",block,goals[i:i+4]) for i in range(0,len(goals),4))
        if block%16!=4:
            jobs.append(("observe",block,[4]))
    submit(parser.parse_args().submit,jobs=jobs,root=Path(__file__).resolve().parent,job_prefix="dg_retry")

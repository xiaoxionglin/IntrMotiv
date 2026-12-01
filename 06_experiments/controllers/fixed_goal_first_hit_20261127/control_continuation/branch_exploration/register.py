"""Collect both matched banks, then run all three command panels on ten approaches."""
from argparse import ArgumentParser
from pathlib import Path
from design import BLOCKS, MOVES, POLICIES
from submit import submit

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    jobs = [("collect", 0, [])]
    for mode in POLICIES:
        for block in BLOCKS:
            for approach in range(MOVES):
                for first in range(0, 16, 8):
                    jobs.append((mode, block, [approach, *range(first, first+8)]))
    submit(parser.parse_args().submit, jobs=jobs, root=Path(__file__).resolve().parent, job_prefix="dg_branch")

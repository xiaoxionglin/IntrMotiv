"""Submit 16 paired-origin uniform rollouts and an independent projection audit."""
import argparse
from pathlib import Path

import native_schedule


def tasks():
    issued = []
    for seed in range(72500, 72516):
        name = f"uniform_{seed}"
        yield name, "run.sh", [seed], issued[:1]
        issued.append(name)
    yield "physical", "run.sh", ["verify"], issued


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    native_schedule.tasks = tasks
    native_schedule.register(Path(__file__).resolve().parent, parser.parse_args().submit)

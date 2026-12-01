"""Print or register one job per DG4 request and a dependent physical audit."""
import argparse
from pathlib import Path

import native_schedule


def tasks():
    pilot = "member_16_4"
    queries = []
    for mode in ("member", "blind"):
        for block in range(16, 32):
            name = f"{mode}_{block}_4"
            yield name, "run.sh", [mode, block, 4], [] if name == pilot else [pilot]
            queries.append(name)
    yield "physical", "physical.sh", [], queries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    native_schedule.tasks = tasks
    native_schedule.register(Path(__file__).resolve().parent, parser.parse_args().submit)

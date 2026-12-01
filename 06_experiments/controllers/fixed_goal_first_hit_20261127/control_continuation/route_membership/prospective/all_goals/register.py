"""Register each missing command once and audit both controllers across the full goal vocabulary."""

import argparse
from pathlib import Path

import native_schedule


BLOCKS = range(16, 32)
MODES = ("member", "blind")
RIVALS = tuple(g for g in range(16) if g != 4)


def tasks():
    pilot = "member_16_0"
    queries = []
    for mode in MODES:
        for block in BLOCKS:
            for i in range(0, len(RIVALS), 4):
                group = RIVALS[i:i+4]
                name = f"{mode}_{block}_{group[0]}"
                yield name, "run.sh", [mode, block, *group], [] if name == pilot else [pilot]
                queries.append(name)
    yield "physical", "physical.sh", [], queries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    native_schedule.tasks = tasks
    native_schedule.register(Path(__file__).resolve().parent, parser.parse_args().submit)

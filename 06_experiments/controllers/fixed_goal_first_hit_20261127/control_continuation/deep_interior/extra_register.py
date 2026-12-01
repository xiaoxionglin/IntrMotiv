"""Use the native study scheduler for the prespecified missing-route experiment."""
import argparse
from pathlib import Path

import register as native_scheduler


def tasks():
    from extend import BLOCK, INDICES

    collected = []
    for tape in INDICES:
        name = f"extra_{BLOCK}_{tape}"
        yield name, "extra.sh", ["collect", BLOCK, tape], collected[:1]
        collected.append(name)
    yield "aware_42_10", "extra.sh", ["act", 42, "aware", 10], collected
    yield "physical", "extra.sh", ["verify"], ["aware_42_10"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    native_scheduler.tasks = tasks
    native_scheduler.register(Path(__file__).resolve().parent, parser.parse_args().submit)

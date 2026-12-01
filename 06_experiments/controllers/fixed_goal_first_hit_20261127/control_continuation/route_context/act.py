"""Use the existing ordered route controller with up to four observed past transitions."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from context import ContextRoutes, ContextBlindRoutes
import native


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("context", "blind"))
    parser.add_argument("block", type=int)
    parser.add_argument("goals", type=int, nargs="+", choices=range(16))
    args = parser.parse_args()
    if args.mode == "context":
        native.RouteLibrary = partial(ContextRoutes, max_history=4)
    else:
        with np.load(HERE / "corrected.npz") as fit:
            weights = fit["planned_action"]
        counts = np.stack([(weights == action).sum(axis=1) for action in range(5)], axis=1)
        native.RouteLibrary = partial(ContextBlindRoutes, modal=counts.argmax(axis=1), max_history=4)
    native.HERE = HERE / args.mode
    native.run(args.block, "route", args.goals)


if __name__ == "__main__":
    main()

"""Use the current sensory neighborhood to check the next stored route action."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from membership import MembershipBlindRoutes, MembershipRoutes
import native


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("member", "blind"))
    parser.add_argument("block", type=int)
    parser.add_argument("goals", type=int, nargs="+", choices=range(16))
    args = parser.parse_args()
    if args.mode == "member":
        native.RouteLibrary = MembershipRoutes
    else:
        with np.load(HERE / "corrected.npz") as fit:
            table = fit["planned_action"]
        counts = np.stack([(table == action).sum(axis=1) for action in range(5)], axis=1)
        native.RouteLibrary = partial(MembershipBlindRoutes, modal=counts.argmax(axis=1))
    native.HERE = HERE / args.mode
    native.run(args.block, "route", args.goals)


if __name__ == "__main__":
    main()

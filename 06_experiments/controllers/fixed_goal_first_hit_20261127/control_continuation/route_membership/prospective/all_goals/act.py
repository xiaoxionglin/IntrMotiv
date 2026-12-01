"""Issue the previously untested commands for the frozen prospective membership controllers."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np

from dg4_actor import BLOCKS, GOAL, MODES, start_provider
from membership import MembershipBlindRoutes, MembershipRoutes
import native


HERE = Path(__file__).resolve().parent
RIVALS = tuple(g for g in range(16) if g != GOAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("block", type=int, choices=BLOCKS)
    parser.add_argument("goals", type=int, nargs="+", choices=RIVALS)
    args = parser.parse_args()
    if len(args.goals) > 4 or len(set(args.goals)) != len(args.goals):
        raise ValueError("A shard must issue between one and four distinct rival requests")
    if args.mode == "member":
        native.RouteLibrary = MembershipRoutes
    else:
        with np.load(HERE / "corrected.npz") as fit:
            table = fit["planned_action"]
        counts = np.stack([(table == action).sum(axis=1) for action in range(5)], axis=1)
        native.RouteLibrary = partial(MembershipBlindRoutes, modal=counts.argmax(axis=1))
    native.HERE = HERE / args.mode
    native.run(args.block, "route", args.goals, start_provider=start_provider, policy_label=args.mode)


if __name__ == "__main__":
    main()

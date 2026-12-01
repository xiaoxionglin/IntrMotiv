"""Issue requests at freshly acquired starts with a frozen ordered route bank."""

import argparse
from functools import partial
from pathlib import Path


HERE = Path(__file__).resolve().parent


def start_provider(block):
    import starts

    start, metadata = starts.read_start(HERE, block)
    return HERE / f"block_{block:02}/starts/receipt.json", start, metadata


def controller(mode):
    import numpy as np
    from context import ContextRoutes, ContextBlindRoutes
    from expanded import BlindRoutes
    from order import OrderedRoutes

    if mode == "ordered":
        return OrderedRoutes
    if mode == "context":
        return partial(ContextRoutes, max_history=4)
    if mode not in ("blind", "contextblind"):
        raise ValueError("Unknown controller")
    with np.load(HERE / "corrected.npz") as fit:
        weights = fit["planned_action"]
    counts = np.stack([(weights == action).sum(axis=1) for action in range(5)], axis=1)
    cls = BlindRoutes if mode == "blind" else ContextBlindRoutes
    return partial(cls, modal=counts.argmax(axis=1))


def main():
    import native
    from register import modes

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=modes(HERE))
    parser.add_argument("block", type=int, choices=range(32))
    parser.add_argument("goals", type=int, nargs="+", choices=range(16))
    args = parser.parse_args()
    native.HERE = HERE / args.mode
    native.RouteLibrary = controller(args.mode)
    native.run(args.block, "route", args.goals, start_provider=start_provider, policy_label=args.mode)


if __name__ == "__main__":
    main()

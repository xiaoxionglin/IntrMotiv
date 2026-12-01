"""Use the calibrated sensory route key at the instant a native action is chosen."""
import argparse
from functools import partial
from pathlib import Path

import numpy as np

from pack import VISUAL_SOURCE, transform


HERE = Path(__file__).resolve().parent
MODES = (*VISUAL_SOURCE, "blind")


def current_feature(mode, bank, core, actor):
    """Use exactly the observation channels recorded by landmark_evidence/collect.py."""
    sensor = core[0, 1136:1149]
    if mode == "bypass":
        visual = None
    elif mode == "rectified":
        visual = core[0, :1136:71]
    elif mode == "raw":
        logits = actor.encoder.DG_projection.last_pre_threshold_logits
        if logits is None or tuple(logits.shape) != (1, 16):
            raise ValueError("Current frozen DG scores must have shape (1, 16)")
        visual = logits.detach().cpu().numpy()[0]
    else:
        raise ValueError(f"Unknown route mode {mode!r}")
    return transform(sensor, visual, bank)


def load_routes(mode, archive, weights, report):
    from order import OrderedRoutes

    layout = report["layout"]
    if (layout["goal_start"], layout["goals"], report["expanded"]) != (1149, 16, 71):
        raise ValueError("Sensory bank requires the C05 physical core and goal layout")

    # Materialize the fitted transform once before the runner closes the NPZ.
    bank = dict(archive)
    source = str(bank["mode"])
    if source not in VISUAL_SOURCE or (mode != "blind" and mode != source):
        raise ValueError(f"Route archive does not match mode {mode!r}")
    args = [bank[key] for key in ("features", "state", "action", "next_winner", "terminal")]
    if mode == "blind":
        from expanded import BlindRoutes

        counts = np.stack([(weights == a).sum(axis=1) for a in range(report["actions"])], axis=1)
        library = BlindRoutes(*args, 16, modal=counts.argmax(axis=1))
    else:
        library = OrderedRoutes(*args, 16)
    return library, partial(current_feature, source, bank)


def main():
    import native

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("block", type=int)
    parser.add_argument("goals", type=int, nargs="+", choices=range(16))
    args = parser.parse_args()
    native.HERE = HERE / args.mode
    native.run(args.block, "route", args.goals, route_adapter=partial(load_routes, args.mode))


if __name__ == "__main__":
    main()

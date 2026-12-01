"""Run identical ordered recall or its goal-blind cycle using the installed bank."""
from functools import partial
from pathlib import Path
import sys
import numpy as np
from expanded import BlindRoutes
from order import OrderedRoutes
import native

HERE = Path(__file__).resolve().parent


if __name__ == "__main__":
    mode, block = sys.argv[1], int(sys.argv[2])
    if mode == "blind":
        with np.load(HERE/"corrected.npz") as fit:
            weights = fit["planned_action"]
        modal = np.stack([(weights==a).sum(axis=1) for a in range(5)],axis=1).argmax(axis=1)
        native.RouteLibrary = partial(BlindRoutes, modal=modal)
    elif mode in ("replacement","original"):
        native.RouteLibrary = OrderedRoutes
    else:
        raise ValueError(f"Unknown bank policy {mode}")
    native.HERE = HERE/mode
    native.run(block, "route", list(map(int, sys.argv[3:])))

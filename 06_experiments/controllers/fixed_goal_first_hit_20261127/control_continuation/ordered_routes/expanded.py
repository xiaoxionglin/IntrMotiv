"""Re-use native full-time route execution, including the goal-independent control."""
import functools
from pathlib import Path
import sys
import numpy as np
from order import OrderedRoutes
from policy import RouteLibrary
import native

HERE = Path(__file__).resolve().parent


class BlindRoutes(OrderedRoutes):
    def __init__(self, *args, modal, **kwargs):
        self.modal = modal
        super().__init__(*args,**kwargs)

    def begin(self):
        super().begin()
        self.surrogate = 0

    def choose(self, feature, state, winner, goal, remaining, fallback):
        if winner == self.surrogate:
            self.surrogate = (self.surrogate+1) % self.goals
            self.cursor = None
        return super().choose(feature, state, winner, self.surrogate, remaining, int(self.modal[state]))


if __name__ == "__main__":
    mode = sys.argv[1]
    with np.load(HERE/"corrected.npz") as fit:
        weights = fit["planned_action"]
    modal = np.stack([(weights==a).sum(axis=1) for a in range(5)],axis=1).argmax(axis=1)
    native.RouteLibrary = dict(ordered=OrderedRoutes, shortest=RouteLibrary,
                               blind=functools.partial(BlindRoutes,modal=modal))[mode]
    native.HERE = HERE/mode
    native.run(int(sys.argv[2]), "route", list(map(int, sys.argv[3:])))

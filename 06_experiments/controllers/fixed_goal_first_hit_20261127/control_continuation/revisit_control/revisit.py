"""One-request recovery from a repeated observation, independent of physical geometry."""
import numpy as np


class Revisit:
    def __init__(self, actions, seed):
        if actions < 2:
            raise ValueError("Need at least two actions")
        self.actions = actions
        self.rng = np.random.default_rng(seed)
        self.seen = set()

    def choose(self, state, preferred):
        if state not in self.seen:
            self.seen.add(state)
            return preferred
        if self.rng.integers(2) == 0:
            return preferred
        alternate = int(self.rng.integers(self.actions - 1))
        return alternate + (alternate >= preferred)

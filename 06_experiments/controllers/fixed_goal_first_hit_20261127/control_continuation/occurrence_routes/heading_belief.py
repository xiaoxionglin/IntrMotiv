"""Complete a pose belief with one-bin heading interpolation in known cells."""
import numpy as np
from scipy.sparse import csr_matrix

from pose_belief import filter_step


def adjacent(key):
    x, y, heading = key
    return (x, y, (heading - 1) % 24), (x, y, (heading + 1) % 24)


class HeadingBelief:
    def __init__(self, base, support):
        self.base = base
        self.index = dict(base.index)
        added = sorted({neighbor for key in base.index for neighbor in adjacent(key)} - base.index.keys())
        self.index.update({key: len(base.index) + i for i, key in enumerate(added)})
        self.keys = np.asarray(list(self.index))
        # The padding index supplies zero likelihood for an absent neighbor.
        self.neighbor_ids = np.asarray(
            [[base.index.get(key, len(base.index)) for key in adjacent(node)] for node in added],
            dtype=int).reshape(-1, 2)
        size = len(self.index)
        self.transitions = []
        for action in range(5):
            row_indices, columns, mass = [], [], []
            for origin, col in self.index.items():
                outcomes = support.outcomes(origin, action, shift_heading=True)
                total = sum(outcomes.values())
                for successor, count in outcomes.items():
                    row = self.index.get(successor)
                    if row is not None:
                        row_indices.append(row)
                        columns.append(col)
                        mass.append(count / total)
            self.transitions.append(csr_matrix((mass, (row_indices, columns)), shape=(size, size)))

    def likelihood(self, candidates):
        original = self.base.likelihood(candidates)
        interpolation = np.r_[original, 0.][self.neighbor_ids].mean(axis=1)
        return np.r_[original, interpolation]

    def update(self, emission, previous=None, action=None):
        transition = self.transitions[action] if previous is not None else None
        return filter_step(emission, previous, transition, self.base.recovery)

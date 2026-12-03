"""First-arrival planning with held-out calibration of unobserved successor mass."""
import numpy as np
from scipy.optimize import brentq

from pose_control import PoseModel
from pose_support import pose_key


def support_strength(counts, observed):
    """Fit n / (n + strength) by Bernoulli maximum likelihood."""
    counts = np.asarray(counts, dtype=float)
    if not len(counts):
        raise ValueError("Successor calibration needs at least one held-out supported row")
    successes = np.sum(observed)
    if successes == len(counts):
        return 0.
    if successes == 0:
        return np.inf
    upper = float(counts.sum()) / successes
    return brentq(lambda strength: np.sum(counts / (counts + strength)) - successes, 0, upper)


class SupportModel(PoseModel):
    def __init__(self, packets, strength, **kwargs):
        super().__init__(packets, **kwargs)
        counts = self.counts.reshape(self.size, self.actions)
        self.support = counts / np.maximum(counts + strength, 1)

    def action_values(self, value):
        return self.support * super().action_values(value)


def logged_transitions(model, tape):
    keys = pose_key(tape["position"], tape["rotation"][:, 1], model.width)
    nodes = np.asarray([model.index.get(key, -1) for key in keys])
    actions = tape["actions"]
    row = nodes[:-1] * model.actions + actions
    known = nodes[:-1] >= 0
    count = np.where(known, model.counts[np.maximum(row, 0)], 0)
    return nodes, row, count


def fit_strength(data):
    training = [(block, tape) for block, tape in data if block < 44]
    counts, matches = [], []
    for first in (32, 36, 40):
        train = [tape for block, tape in training if not first <= block < first + 4]
        model = PoseModel(train)
        edges = set(zip(model.rows, model.successors))
        for block, tape in training:
            if first <= block < first + 4:
                nodes, rows, n = logged_transitions(model, tape)
                keep = n > 0
                counts.extend(n[keep])
                matches.extend((row, dest) in edges for row, dest in zip(rows[keep], nodes[1:][keep]))
    return support_strength(counts, matches)

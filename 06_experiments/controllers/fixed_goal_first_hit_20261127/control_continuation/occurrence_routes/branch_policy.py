"""Goal-free sampling of the least observed actions at the current state."""
from collections import defaultdict

import numpy as np


class BranchSampler:
    def __init__(self, actions=5):
        self.actions = actions
        self.counts = defaultdict(lambda: np.zeros(actions, dtype=np.int64))

    def observe(self, state, action):
        self.counts[state][action] += 1

    def choose(self, state, order, *, targeted):
        if not targeted:
            return int(order[0])
        counts = self.counts[state]
        return int(order[np.argmin(counts[order])])

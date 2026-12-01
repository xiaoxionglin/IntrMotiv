"""Refine ordered route lookup with repeated discrete state/action histories."""
from collections import defaultdict, deque

import numpy as np
from scipy.spatial import cKDTree

from order import OrderedRoutes


class ContextRoutes(OrderedRoutes):
    def __init__(self, features, state, action, next_winner, terminal, goals,
                 neighbors=32, *, max_history=4):
        if not isinstance(max_history, int) or not 1 <= max_history <= 4:
            raise ValueError("History cap must be in 1..4")
        self.max_history = max_history
        super().__init__(features, state, action, next_winner, terminal, goals, neighbors)
        # Keep the canonical zero/one-edge trees, including their tie ordering.
        # Extra contexts must repeat in separate recorded segments. This test
        # is independent of requested goal, future winners and path length.
        segment = np.r_[0, np.cumsum(terminal[:-1],dtype=np.int32)]
        self.index_counts = {}
        for depth in range(2, max_history + 1):
            groups = defaultdict(list)
            for i in range(depth, len(state)):
                if segment[i] != segment[i-depth]:
                    continue
                history = tuple(v for j in range(i-1,i-depth-1,-1)
                                for v in (int(state[j]), int(action[j])))
                groups[(int(state[i]), *history)].append(i)
            retained = 0
            one_segment = 0
            for key, rows in groups.items():
                if segment[rows[0]] == segment[rows[-1]]:
                    one_segment += 1
                    continue
                idx = np.array(rows)
                self.indices[key] = idx,cKDTree(features[idx])
                retained += 1
            self.index_counts[depth] = dict(retained=retained, single_segment=one_segment)

    def begin(self):
        super().begin()
        self.history = deque(maxlen=self.max_history)
        self.lookup_depths = [0] * (self.max_history + 1)
        self.last_depth = 0

    def retrieval_keys(self, state):
        newest = tuple(reversed(self.history))
        for depth in range(len(newest), 1, -1):
            self.last_depth = depth
            yield (state, *(v for edge in newest[:depth] for v in edge))
        for key in super().retrieval_keys(state):
            self.last_depth = (len(key)-1) // 2
            yield key

    def choose(self, feature, state, winner, goal, remaining, fallback):
        before = self.retrievals
        act = super().choose(feature, state, winner, goal, remaining, fallback)
        if self.retrievals > before and self.cursor is not None:
            self.lookup_depths[self.last_depth] += 1
        self.history.append((int(state), int(act)))
        return act

    def stats(self):
        return dict(matches_by_depth=self.lookup_depths.copy(), fallback_decisions=self.fallbacks,
                    index_counts_by_depth=self.index_counts)


def ContextBlindRoutes(*args, modal, **kwargs):
    """Combine the canonical command-blind surrogate policy with this exact same lookup."""
    from expanded import BlindRoutes

    class BlindContext(BlindRoutes, ContextRoutes):
        pass

    return BlindContext(*args, modal=modal, **kwargs)

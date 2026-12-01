"""Rank reachable route suffixes by observed rival encounters before the target."""
import numpy as np
from policy import RouteLibrary


class OrderedRoutes(RouteLibrary):
    def begin(self):
        super().begin()
        self.seen = np.zeros(self.goals, dtype=bool)

    def choose(self, feature, state, winner, goal, remaining, fallback):
        if winner < self.goals:
            self.seen[winner] = True
        return super().choose(feature, state, winner, goal, remaining, fallback)

    def rank(self, candidates, distances, goal):
        times = self.times[candidates]
        arrival = times[:,goal]
        precedes = (times > 0) & (times < arrival[:,None])
        rivals = np.count_nonzero(precedes & ~self.seen, axis=1)
        return np.lexsort((candidates, distances, arrival, rivals))[0]

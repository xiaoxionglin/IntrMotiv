"""Finite-budget first-arrival control on a deterministic sensory graph."""
from collections import Counter, defaultdict
from functools import lru_cache


class ContingentGoal:
    def __init__(self, transitions, observations, actions, goal):
        self.transitions = transitions
        self.observations = observations
        self.actions = tuple(actions)
        self.goal = goal

    def initial(self, starts, observed):
        return self._histogram(s for s in starts if self.observations.get(s) == observed and s != self.goal)

    @staticmethod
    def _histogram(states):
        return tuple(sorted(Counter(states).items()))

    def split(self, belief, action):
        branches = defaultdict(Counter)
        hit = 0
        for state, count in belief:
            successor = self.transitions.get((state, action))
            if successor == self.goal:
                hit += count
            elif successor in self.observations:
                branches[self.observations[successor]][successor] += count
        return hit, {obs: tuple(sorted(counts.items())) for obs, counts in branches.items()}

    @lru_cache(maxsize=None)
    def reachable(self, state, horizon):
        return state == self.goal or (horizon > 0 and any(
            self.reachable(successor, horizon - 1) for action in self.actions
            if (successor := self.transitions.get((state, action))) is not None
        ))

    @lru_cache(maxsize=None)
    def value(self, belief, horizon, branches):
        if not belief or horizon == 0:
            return 0
        if branches == 0:
            return sum(count for state, count in belief if self.reachable(state, horizon))
        return max(self.action_values(belief, horizon, branches))

    def action_values(self, belief, horizon, branches):
        scores = []
        for action in self.actions:
            hit, children = self.split(belief, action)
            value = hit + sum(self.value(child, horizon - 1, branches - 1) for child in children.values())
            scores.append(value)
        return scores

    def choose(self, belief, horizon, branches, fallback):
        if not belief:
            return fallback
        scores = self.action_values(belief, horizon, branches)
        return self.actions[max(range(len(scores)), key=scores.__getitem__)] if max(scores) else fallback

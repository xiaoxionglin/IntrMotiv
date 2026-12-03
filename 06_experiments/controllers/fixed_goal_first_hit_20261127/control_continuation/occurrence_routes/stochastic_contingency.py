"""Small sparse stochastic reference for finite-horizon first arrival."""
from collections import defaultdict
from functools import lru_cache


class StochasticContingency:
    def __init__(self, transitions, emissions, actions, goal):
        self.transitions = transitions
        self.emissions = emissions
        self.actions = tuple(actions)
        self.goal = goal

    def named_split(self, belief, action):
        children = defaultdict(lambda: defaultdict(float))
        hit = 0.
        for state, weight in belief:
            for successor, probability in self.transitions.get((state, action), {}).items():
                mass = weight * probability
                if successor == self.goal:
                    hit += mass
                elif mass:
                    for observed, likelihood in self.emissions.get(successor, {}).items():
                        if likelihood:
                            children[observed][successor] += mass * likelihood
        return hit, {symbol: tuple(sorted(child.items())) for symbol, child in children.items()}

    def split(self, belief, action):
        hit, children = self.named_split(belief, action)
        return hit, list(children.values())

    @lru_cache(maxsize=None)
    def known_value(self, state, horizon):
        if state == self.goal:
            return 1.
        if horizon == 0:
            return 0.
        return max(sum(probability * self.known_value(successor, horizon - 1)
                       for successor, probability in self.transitions.get((state, action), {}).items())
                   for action in self.actions)

    def action_values(self, belief, horizon, branches):
        values = []
        for action in self.actions:
            hit, children = self.split(belief, action)
            values.append(hit + sum(self.upper(child, horizon - 1, branches - 1) for child in children))
        return values

    @lru_cache(maxsize=None)
    def upper(self, belief, horizon, branches):
        if horizon == 0 or not belief:
            return 0.
        if branches == 0:
            return sum(weight * self.known_value(state, horizon) for state, weight in belief)
        return max(self.action_values(belief, horizon, branches))

    @lru_cache(maxsize=None)
    def realized(self, belief, horizon, branches):
        if horizon == 0 or not belief:
            return 0.
        values = self.action_values(belief, horizon, min(branches, horizon))
        action = self.actions[max(range(len(values)), key=values.__getitem__)]
        hit, children = self.split(belief, action)
        return hit + sum(self.realized(child, horizon - 1, branches) for child in children)

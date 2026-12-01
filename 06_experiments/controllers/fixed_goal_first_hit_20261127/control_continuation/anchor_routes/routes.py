"""One witnessed action prefix per landmark from each recognizable route origin."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Route:
    actions: np.ndarray
    winners: np.ndarray


class Anchor:
    def __init__(self, source, goals=16):
        self.source = source
        self.goals = goals
        self.routes = {}
        self.blind = None
        self.blind_coverage = -1

    def priority(self, winners):
        return len(winners)

    def observe(self, actions, winners):
        actions = np.asarray(actions, dtype=np.int16)
        winners = np.asarray(winners, dtype=np.int16)
        if len(actions) != len(winners) or not len(actions):
            raise ValueError("A tape requires one observed successor per action")
        visible = set(winners.tolist()) | {self.source}
        coverage = len(visible.intersection(range(self.goals)))
        if coverage > self.blind_coverage:
            self.blind = Route(actions.copy(), winners.copy())
            self.blind_coverage = coverage
        for goal in visible.intersection(range(self.goals)) - {self.source}:
            stop = int(np.flatnonzero(winners == goal)[0]) + 1
            if goal not in self.routes or self.priority(winners[:stop]) < self.priority(self.routes[goal].winners):
                self.routes[goal] = Route(actions[:stop].copy(), winners[:stop].copy())

    @property
    def missing(self):
        return sorted(set(range(self.goals)) - {self.source} - self.routes.keys())


class Replay:
    def __init__(self, anchors, blind=False):
        self.anchors = anchors
        self.blind = blind
        self.begin()

    def begin(self):
        self.route = None
        self.steps = 0
        self.executed = 0
        self.diverged = False
        self.supported = False

    def choose(self, origin, winner, goal):
        if self.steps == 0:
            anchor = self.anchors.get(origin)
            if anchor is not None:
                self.supported = goal in anchor.routes
                self.route = anchor.blind if self.blind else anchor.routes.get(goal, anchor.blind)
        elif self.route is not None and winner != self.route.winners[self.steps - 1]:
            self.diverged = True
            self.route = None
        index = self.steps
        self.steps += 1
        if self.route is not None and index < len(self.route.actions):
            self.executed += 1
            return int(self.route.actions[index])
        self.route = None
        return index % 5

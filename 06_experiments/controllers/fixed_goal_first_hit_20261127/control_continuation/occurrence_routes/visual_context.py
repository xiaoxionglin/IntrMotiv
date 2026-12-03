"""Reward-free observation context without coordinates or pose bins."""
from collections import Counter, defaultdict

import numpy as np

MISSING = -1
MODES = ("visual", "action", "view", "view_action")


def context_keys(states, actions, mode):
    states = np.asarray(states)
    if len(states) != len(actions) + 1:
        raise ValueError("Visual observations and actions are misaligned")
    views = np.r_[MISSING, states[:-1]]
    previous = np.r_[MISSING, actions]
    if mode == "visual":
        return states.tolist()
    if mode == "action":
        return list(zip(states.tolist(), previous.tolist()))
    if mode == "view":
        return list(zip(states.tolist(), views.tolist()))
    if mode == "view_action":
        return list(zip(states.tolist(), views.tolist(), previous.tolist()))
    raise ValueError(f"Unknown visual context {mode}")


class ConditionalTransitions:
    def __init__(self):
        self.transitions = defaultdict(Counter)
        self.tapes = defaultdict(set)

    def observe(self, origin, action, successor, tape):
        key = (origin, int(action))
        self.transitions[key][int(successor)] += 1
        self.tapes[key].add(tape)

    def distribution(self, origin, action, min_tapes=1):
        key = (origin, int(action))
        if len(self.tapes.get(key, ())) < min_tapes:
            return None
        return self.transitions[key]

"""Finite-horizon first-arrival control from empirical reward-free transitions."""
import numpy as np

from pose_support import pose_key, zone


class TransitionGraph:
    """Empirical finite-horizon first-arrival dynamics on discrete states."""

    def __init__(self, origins, successors, chosen, size, actions=5):
        self.actions = actions
        self.successors = np.asarray(successors)
        self.rows = np.asarray(origins) * actions + np.asarray(chosen)
        self.counts = np.bincount(self.rows, minlength=size * actions)
        self.size = size

    def action_values(self, value):
        summed = np.bincount(self.rows, weights=value[self.successors], minlength=len(self.counts))
        return (summed / np.maximum(self.counts, 1)).reshape(-1, self.actions)

    def solve_regions(self, flags, choice, horizon=128):
        value = (flags == choice).astype(np.float64)
        decision = np.full((horizon + 1, self.size), -1, dtype=np.int16)
        probabilities = np.zeros_like(decision, dtype=np.float64)
        probabilities[0] = value
        for remaining in range(1, horizon + 1):
            estimates = self.action_values(value)
            best = estimates.argmax(axis=1)
            value = estimates[np.arange(self.size), best]
            active = (flags == -1) & (value > 0)
            decision[remaining, active] = best[active]
            value[flags == choice] = 1
            value[flags == 1 - choice] = 0
            probabilities[remaining] = value
        return decision, probabilities


class PoseModel(TransitionGraph):
    """An oracle-localized diagnostic with the same primitive action interface."""

    def __init__(self, packets, width=100, actions=5):
        self.width = width
        index = {}
        origins, successors, chosen = [], [], []
        for tape in packets:
            keys = pose_key(tape["position"], tape["rotation"][:, 1], width)
            ids = [index.setdefault(key, len(index)) for key in keys]
            origins.extend(ids[:-1])
            successors.extend(ids[1:])
            chosen.extend(tape["actions"])
        self.index = index
        self.position = np.asarray(list(index))[:, :2] * width
        super().__init__(origins, successors, chosen, len(index), actions)

    def solve(self, points, choice, horizon=128):
        flags = zone(self.position, points, self.width, choice)
        return self.solve_regions(flags, choice, horizon)

    def belief_action(self, belief, continuation, points, choice):
        """Maximize expected first-arrival value across visual hypotheses."""
        active = zone(self.position, points, self.width, choice) == -1
        estimate = (belief * active) @ self.action_values(continuation)
        best = int(estimate.argmax())
        return best if estimate[best] > 0 else -1

    def lookup(self, xy, yaw, remaining, policy):
        key = pose_key(np.asarray(xy)[None], np.asarray([yaw]), self.width)[0]
        index = self.index.get(key)
        if index is None:
            return -1
        return int(policy[remaining, index])

"""Finite-horizon first-arrival control from empirical reward-free transitions."""
import numpy as np

from pose_support import pose_key, zone


def earliest_maximizer(probability, moment):
    """Prefer the earliest successful arrival among probability-maximizing actions."""
    tied = probability == np.max(probability, axis=-1, keepdims=True)
    return np.argmin(np.where(tied, moment, np.inf), axis=-1)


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

    def solve_regions(self, flags, choice, horizon=128, *, arrival_slack=False):
        target = flags == choice
        value = target.astype(np.float64)
        if arrival_slack:
            value /= horizon + 1
        decision = np.full((horizon + 1, self.size), -1, dtype=np.int16)
        probabilities = np.zeros_like(decision, dtype=np.float64)
        probabilities[0] = value
        for remaining in range(1, horizon + 1):
            estimates = self.action_values(value)
            best = estimates.argmax(axis=1)
            value = estimates[np.arange(self.size), best]
            active = (flags == -1) & (value > 0)
            decision[remaining, active] = best[active]
            value[target] = (remaining + 1) / (horizon + 1) if arrival_slack else 1
            value[flags == 1 - choice] = 0
            probabilities[remaining] = value
        return decision, probabilities

    def arrival_moments(self, policy, probabilities, *, prefer_early=False):
        """Evaluate success-weighted arrival time, optionally improving probability ties."""
        decision = policy.copy()
        moments = np.zeros_like(probabilities)
        states = np.arange(self.size)
        for remaining in range(1, len(probabilities)):
            previous = remaining - 1
            step_cost = self.action_values(moments[previous] + probabilities[previous])
            active = policy[remaining] >= 0
            if prefer_early:
                probability = self.action_values(probabilities[previous])
                best = earliest_maximizer(probability, step_cost)
                decision[remaining, active] = best[active]
            moments[remaining, active] = step_cost[states[active], decision[remaining, active]]
        return decision, moments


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

    def goal_regions(self, points, choice, *, avoid_rival=True):
        flags = zone(self.position, points, self.width, choice)
        if not avoid_rival:
            flags[flags == 1 - choice] = -1
        return flags

    def solve(self, points, choice, horizon=128, *, avoid_rival=True, arrival_slack=False):
        flags = self.goal_regions(points, choice, avoid_rival=avoid_rival)
        return self.solve_regions(flags, choice, horizon, arrival_slack=arrival_slack)

    def belief_action(self, belief, continuation, points, choice, *, arrival_moment=None,
                      avoid_rival=True, retry_risk=None):
        """Maximize expected first-arrival value across visual hypotheses."""
        active = self.goal_regions(points, choice, avoid_rival=avoid_rival) == -1
        weights = belief * active
        estimate = weights @ self.action_values(continuation)
        if retry_risk is not None:
            action, risk = retry_risk
            holding = min(estimate[action], weights @ continuation)
            estimate[action] = (1 - risk) * estimate[action] + risk * holding
        if arrival_moment is None:
            best = int(estimate.argmax())
        else:
            cost = weights @ self.action_values(arrival_moment + continuation)
            best = int(earliest_maximizer(estimate, cost))
        return best if estimate[best] > 0 else -1

    def lookup(self, xy, yaw, remaining, policy):
        key = pose_key(np.asarray(xy)[None], np.asarray([yaw]), self.width)[0]
        index = self.index.get(key)
        if index is None:
            return -1
        return int(policy[remaining, index])

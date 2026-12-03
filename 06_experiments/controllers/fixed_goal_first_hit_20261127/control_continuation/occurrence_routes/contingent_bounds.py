"""Finite-horizon arrival bounds for an empirical sparse pose graph."""
import numpy as np
from scipy.sparse import csr_matrix


def action_kernels(graph):
    """Use the same empirical row normalization as the exact-entry planner."""
    kernels = []
    for action in range(graph.actions):
        rows = graph.rows % graph.actions == action
        source = graph.rows[rows] // graph.actions
        successor = graph.successors[rows]
        probability = 1 / graph.counts[graph.rows[rows]]
        kernels.append(csr_matrix((probability, (successor, source)), shape=(graph.size, graph.size)))
    return kernels


def reactive_lower_values(transitions, emissions, continuation, prior):
    """Values of feasible first actions followed by a fixed observation policy."""
    physical = emissions.shape[1]
    current = continuation[0].copy()
    lower_q = np.zeros((len(continuation), physical, len(transitions)))
    for remaining in range(1, len(continuation)):
        upper_q = np.column_stack([matrix.T @ continuation[remaining - 1] for matrix in transitions])[:physical]
        action_for_symbol = (emissions @ (prior[:, None] * upper_q)).argmax(axis=1)
        lower = np.column_stack([matrix.T @ current for matrix in transitions])[:physical]
        lower_q[remaining] = lower
        current = continuation[remaining].copy()
        current[:physical] = 0.
        for action in range(len(transitions)):
            probability = np.asarray(emissions[action_for_symbol == action].sum(axis=0)).ravel()
            current[:physical] += probability * lower[:, action]
    return lower_q


def action_bounds(belief, horizon, depth, min_mass, transitions, emissions, continuation, target,
                  *, lower_q=None, max_expansions=None):
    """Return one lower/upper interval per first action.

    Physical nodes precede absorbing event nodes in the graph. The sparse
    emission matrix covers physical nodes only. Missing row mass has no modeled
    continuation, as in the fitted graph.
    """
    physical = emissions.shape[1]
    if not 1 <= depth <= horizon:
        raise ValueError("Search depth must be between one and the remaining horizon")
    if len(belief) != physical:
        raise ValueError("The belief and emission index must match")
    if max_expansions is not None and max_expansions < 0:
        raise ValueError("Expansion budget must be nonnegative")
    kernels = [matrix[:, :physical] for matrix in transitions]
    next_observation_mass = np.asarray(emissions.sum(axis=0)).ravel()

    def interval(weights, remaining, levels, budget):
        if remaining == 0 or not weights.any():
            return 0., 0.
        if levels == 0 or weights.sum() < min_mass or budget == [0]:
            low = 0. if lower_q is None else float((weights @ lower_q[remaining]).max())
            return low, float(weights @ continuation[remaining, :physical])
        if budget is not None:
            budget[0] -= 1
        options = [expand(matrix, weights, remaining, levels, budget) for matrix in kernels]
        options = np.asarray(options)
        return options[:, 0].max(), options[:, 1].max()

    def expand(matrix, weights, remaining, levels, budget):
        predicted = matrix @ weights
        next_time = remaining - 1
        low = high = predicted[target] * continuation[next_time, target]
        if next_time == 0:
            return low, high
        possible = predicted[:physical]
        if levels == 1 or budget == [0]:
            if lower_q is not None:
                children = emissions @ (possible[:, None] * lower_q[next_time])
                low += children.max(axis=1).sum()
            high += (possible * next_observation_mass) @ continuation[next_time, :physical]
            return low, high
        symbol_mass = emissions @ possible
        for symbol in np.argsort(-symbol_mass, kind="stable"):
            if symbol_mass[symbol] <= 0:
                break
            begin, end = emissions.indptr[symbol:symbol + 2]
            ids = emissions.indices[begin:end]
            child = np.zeros(physical)
            child[ids] = possible[ids] * emissions.data[begin:end]
            lower, upper = interval(child, next_time, levels - 1, budget)
            low += lower
            high += upper
        return low, high

    return np.asarray([expand(matrix, np.asarray(belief), horizon, depth,
                              None if max_expansions is None else [max_expansions])
                       for matrix in kernels])


def certified_action(bounds, atol=1e-12):
    """Choose a provably maximal action, or return -1 for an unresolved ranking."""
    if len(bounds) == 1:
        return 0
    candidate = int(bounds[:, 0].argmax())
    alternatives = np.delete(bounds[:, 1], candidate)
    return candidate if bounds[candidate, 0] + atol >= alternatives.max() else -1


def prefer_certified_improvement(bounds, incumbent, atol=1e-12):
    """Override a baseline only when a feasible action beats its upper bound."""
    candidate = int(bounds[:, 0].argmax())
    return candidate if bounds[candidate, 0] > bounds[incumbent, 1] + atol else incumbent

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


def action_bounds(belief, horizon, depth, min_mass, transitions, emissions, continuation, target):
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

    def interval(weights, remaining, levels):
        if remaining == 0 or not weights.any():
            return 0., 0.
        if levels == 0 or weights.sum() < min_mass:
            return 0., float(weights @ continuation[remaining, :physical])
        options = expand(weights, remaining, levels)
        return options[:, 0].max(), options[:, 1].max()

    def expand(weights, remaining, levels):
        options = []
        for matrix in transitions:
            predicted = matrix[:, :physical] @ weights
            low = high = predicted[target] * continuation[remaining - 1, target]
            if remaining > 1:
                possible = predicted[:physical]
                symbols = np.flatnonzero(emissions @ possible)
                for symbol in symbols:
                    begin, end = emissions.indptr[symbol:symbol + 2]
                    ids = emissions.indices[begin:end]
                    child = np.zeros(physical)
                    child[ids] = possible[ids] * emissions.data[begin:end]
                    lower, upper = interval(child, remaining - 1, levels - 1)
                    low += lower
                    high += upper
            options.append((low, high))
        return np.asarray(options)

    return expand(np.asarray(belief), horizon, depth)


def certified_action(bounds, atol=1e-12):
    """Choose a provably maximal action, or return -1 for an unresolved ranking."""
    if len(bounds) == 1:
        return 0
    candidate = int(bounds[:, 0].argmax())
    alternatives = np.delete(bounds[:, 1], candidate)
    return candidate if bounds[candidate, 0] + atol >= alternatives.max() else -1

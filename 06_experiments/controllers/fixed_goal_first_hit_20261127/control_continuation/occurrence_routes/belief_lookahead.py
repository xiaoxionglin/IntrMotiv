"""Use one predicted future observation in first-arrival action selection."""
import numpy as np
from scipy.sparse import csr_matrix

from visual_graph import prototype_prefix


def observation_kernel(localizer, prototypes=128):
    """Estimate a distribution over frozen visual clusters at each graph state."""
    centers = prototype_prefix(localizer.views, prototypes)
    symbol = np.concatenate([(batch @ centers.T).argmax(axis=1)
                             for batch in np.array_split(localizer.views, 16)])
    nodes = localizer.view_nodes
    counts = np.bincount(nodes, minlength=len(localizer.index))
    # A successor without an archived view receives an explicit unknown symbol.
    missing = np.flatnonzero(counts == 0)
    return csr_matrix(
        (np.r_[1 / counts[nodes], np.ones(len(missing))],
         (np.r_[symbol, np.full(len(missing), len(centers))], np.r_[nodes, missing])),
        shape=(len(centers) + 1, len(localizer.index)),
    )


def observation_backup(belief, transitions, emission, flags, choice, next_q):
    """Score each first action, marginalizing the next observation before replanning."""
    current = np.atleast_2d(belief) * (flags == -1)
    nonterminal = flags == -1
    scores = []
    for kernel in transitions:
        predicted = (kernel @ current.T).T
        arrived = predicted[:, flags == choice].sum(axis=1)
        remaining = predicted * nonterminal
        by_observation = np.stack([
            (emission @ (remaining * next_q[:, action]).T).T
            for action in range(next_q.shape[1])
        ], axis=-1)
        scores.append(arrived + by_observation.max(axis=-1).sum(axis=1))
    return np.column_stack(scores)

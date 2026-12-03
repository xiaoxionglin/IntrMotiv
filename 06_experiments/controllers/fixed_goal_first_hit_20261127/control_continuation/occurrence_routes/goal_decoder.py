"""Fit the probability of physical goal proximity directly from a view."""
import numpy as np


def ridge(x, labels):
    """Return a linear readout with a centered intercept and fixed regularization."""
    origin = x.mean(axis=0)
    prior = labels.mean(axis=0)
    centered = x - origin
    gram = centered.T @ centered
    gram.flat[:: len(gram) + 1] += x.shape[1]
    weight = np.linalg.solve(gram, centered.T @ (labels - prior))
    return weight, prior - origin @ weight


def goal_labels(position, centers, radius=200):
    # Avoid a query-by-center-by-coordinate temporary.
    squared = ((position ** 2).sum(axis=1, keepdims=True) + (centers ** 2).sum(axis=1)
               - 2 * position @ centers.T)
    return (squared <= radius ** 2).astype(np.float32)

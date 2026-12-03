"""Calibrated cosine likelihoods over observable pose bins."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from pose_belief import normalized_rows


class CosinePoseLikelihood:
    def __init__(self, belief):
        self.belief = belief
        self.order = np.argsort(belief.view_nodes, kind="stable")
        self.nodes, self.first = np.unique(belief.view_nodes[self.order], return_index=True)
        self.node_columns = {int(node): i for i, node in enumerate(self.nodes)}

    def compare(self, query):
        similarities = normalized_rows(np.atleast_2d(query).astype(np.float32)) @ self.belief.views.T
        k = min(self.belief.neighbors, similarities.shape[1])
        sample = np.argpartition(-similarities, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(similarities, sample, axis=1), axis=1)
        nearest = self.belief.view_nodes[np.take_along_axis(sample, order, axis=1)]
        scores = np.maximum.reduceat(similarities[:, self.order], self.first, axis=1)
        return scores, nearest

    def emission(self, scores, scale, restrict_to=None):
        value = np.zeros(len(self.belief.index))
        value[self.nodes] = np.exp(scale * (scores - scores.max()))
        if restrict_to is not None:
            masked = np.zeros_like(value)
            masked[restrict_to] = value[restrict_to]
            return masked
        return value


def fit_scale(scores, truth):
    """Fit a single nonnegative concentration to held-out pose labels."""
    centered = scores - scores.max(axis=1, keepdims=True)
    true = centered[np.arange(len(centered)), truth]

    def objective(parameter):
        logits = parameter[0] * centered
        partition = logsumexp(logits, axis=1)
        mean_similarity = (np.exp(logits - partition[:, None]) * centered).sum(axis=1)
        return (partition - parameter[0] * true).mean(), np.array([(mean_similarity - true).mean()])

    result = minimize(objective, [1.], jac=True, method="L-BFGS-B", bounds=[(0., None)])
    if not result.success:
        raise RuntimeError(f"Cosine scale calibration failed: {result.message}")
    return float(result.x[0])

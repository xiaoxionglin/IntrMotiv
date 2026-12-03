"""Localize graph state from visual matches and action-conditioned transitions."""
import numpy as np
from scipy.sparse import csr_matrix


def normalized_rows(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def empirical_transitions(origins, successors, chosen, size):
    matrices = []
    for action in range(5):
        take = chosen == action
        count = np.bincount(origins[take], minlength=size)
        mass = 1 / count[origins[take]]
        matrices.append(csr_matrix((mass, (successors[take], origins[take])), shape=(size, size)))
    return matrices


def observe_prediction(emission, prediction, recovery):
    retained = (1 - recovery) * prediction
    background = max(0., 1 - retained.sum()) / len(prediction)
    weights = emission * (retained + background)
    return weights / weights.sum()


def filter_step(emission, previous, transition, recovery):
    if previous is None:
        return emission / emission.sum()
    return observe_prediction(emission, transition @ previous, recovery)


class PoseBelief:
    def __init__(self, packets, pose_keys, *, width=100, recovery=0.05, neighbors=32,
                 reverse=False, distinct=False):
        self.recovery = recovery
        self.neighbors = neighbors
        self.index = {}
        origins, successors, chosen, views = [], [], [], []
        for tape in packets:
            keys = pose_keys(tape["position"], tape["rotation"][:, 1], width)
            ids = [self.index.setdefault(key, len(self.index)) for key in keys]
            origins.extend(ids[:-1])
            successors.extend(ids[1:])
            chosen.extend(tape["actions"])
            views.append(tape["projection_input"][:-1])
        self.keys = np.asarray(list(self.index))
        self.view_nodes = np.asarray(origins)
        self.views = normalized_rows(np.concatenate(views).astype(np.float32))
        self.distinct = distinct
        if distinct:
            self.view_order = np.argsort(self.view_nodes, kind="stable")
            self.observed_nodes, self.first_view = np.unique(
                self.view_nodes[self.view_order], return_index=True)
        origins, successors, chosen = map(np.asarray, (origins, successors, chosen))
        size = len(self.index)
        # A known origin contributes a normalized column. Recovery restores unsupported mass.
        self.transitions = empirical_transitions(origins, successors, chosen, size)
        if reverse:
            self.reverse_transitions = empirical_transitions(successors, origins, chosen, size)

    def visual_neighbors(self, feature, *, excluded=None):
        feature = normalized_rows(np.atleast_2d(feature).astype(np.float32))
        similarity = feature @ self.views.T
        available = len(self.views)
        if excluded is not None:
            similarity[:, excluded] = -np.inf
            available -= int(np.count_nonzero(excluded))
        k = min(self.neighbors, available)
        if k == 0:
            raise ValueError("Visual retrieval requires at least one reference")
        sample = np.argpartition(-similarity, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(similarity, sample, axis=1), axis=1)
        neighbors = np.take_along_axis(sample, order, axis=1)
        return neighbors, np.take_along_axis(similarity, neighbors, axis=1)

    def visual_candidates(self, feature):
        if self.distinct:
            query = normalized_rows(np.atleast_2d(feature).astype(np.float32))
            frame_scores = query @ self.views.T
            pose_scores = np.maximum.reduceat(frame_scores[:, self.view_order], self.first_view, axis=1)
            order = np.argsort(-pose_scores, axis=1, kind="stable")[:, :self.neighbors]
            return self.observed_nodes[order]
        neighbors, _ = self.visual_neighbors(feature)
        return self.view_nodes[neighbors]

    def likelihood(self, nodes):
        emission = np.zeros(len(self.index))
        np.maximum.at(emission, nodes, 1 / np.arange(1, len(nodes) + 1))
        return emission

    def update(self, emission, previous=None, action=None):
        transition = self.transitions[action] if previous is not None else None
        return filter_step(emission, previous, transition, self.recovery)

    def update_compatible(self, emission, previous=None, action=None, *, reverse=False):
        """Allocate incompatible transition mass to the current visual candidates."""
        visual = emission / emission.sum()
        if previous is None:
            return visual
        transitions = self.reverse_transitions if reverse else self.transitions
        prediction = transitions[action] @ previous
        retained = min(1.0, (1 - self.recovery) * prediction[emission > 0].sum())
        if retained == 0:
            return visual
        supported = emission * prediction
        return retained * (supported / supported.sum()) + (1 - retained) * visual

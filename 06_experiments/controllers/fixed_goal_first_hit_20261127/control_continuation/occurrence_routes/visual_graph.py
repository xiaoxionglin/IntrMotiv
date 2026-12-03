"""Build an action graph using frozen visual observations alone."""
import numpy as np

from pose_belief import normalized_rows
from pose_control import TransitionGraph


def prototype_prefix(features, count):
    """Greedily cover observed views with farthest-first cosine prototypes."""
    features = normalized_rows(features.astype(np.float32))
    best = np.full(len(features), -np.inf)
    selected = []
    next_row = 0
    for _ in range(min(count, len(features))):
        selected.append(next_row)
        best = np.maximum(best, features @ features[next_row])
        best[selected] = np.inf
        next_row = int(best.argmin())
    return features[selected]


class VisualGraph:
    def __init__(self, packets, prototypes):
        self.prototypes = prototypes
        origins, successors, actions = [], [], []
        for tape in packets:
            states, _ = self.assign(tape["projection_input"])
            origins.extend(states[:-1])
            successors.extend(states[1:])
            actions.extend(tape["actions"])
        self.dynamics = TransitionGraph(origins, successors, actions, len(prototypes))
        self.origins = np.asarray(origins)
        self.successors = np.asarray(successors)
        self.actions = np.asarray(actions)

    def assign(self, views):
        images = normalized_rows(np.atleast_2d(views).astype(np.float32))
        similarity = images @ self.prototypes.T
        winner = similarity.argmax(axis=1)
        return winner, similarity[np.arange(len(winner)), winner]

    def regions(self, exemplar_views):
        keys, _ = self.assign(exemplar_views)
        if keys[0] == keys[1]:
            return None
        flags = np.full(len(self.prototypes), -1)
        flags[keys] = np.arange(2)
        return flags

    def solve(self, exemplar_views, choice, horizon=128):
        flags = self.regions(exemplar_views)
        if flags is None:
            return None
        return self.dynamics.solve_regions(flags, choice, horizon)[0]

    def belief_action(self, view, continuation, flags, neighbors=32):
        similarity = normalized_rows(np.atleast_2d(view).astype(np.float32))[0] @ self.prototypes.T
        indices = np.argsort(-similarity, kind="stable")[:neighbors]
        ranks = 1 / np.arange(1, len(indices) + 1)
        weighted = ranks * (flags[indices] == -1)
        q = weighted @ self.dynamics.action_values(continuation)[indices]
        best = int(q.argmax())
        return best if q[best] > 0 else -1

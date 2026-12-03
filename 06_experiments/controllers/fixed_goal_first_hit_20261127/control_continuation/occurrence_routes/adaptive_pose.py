"""Refine pose cells near the requested regions while retaining coarse routes elsewhere."""

import numpy as np

from arrival_events import ArrivalEvents
from nested_pose import fine_key
from pose_control import TransitionGraph
from pose_support import pose_key


class AdaptivePose(TransitionGraph):
    def __init__(self, packets, points, *, radius=300, actions=5, preserve_parent=False):
        self.points = np.asarray(points)
        self.radius = radius
        self.index = {}
        parent_index = {}
        parents = []
        origins, successors, chosen = [], [], []
        for tape in packets:
            keys, coarse = self.keys(tape["position"], tape["rotation"][:, 1])
            ids = []
            for key, parent in zip(keys, coarse, strict=True):
                if key not in self.index:
                    self.index[key] = len(self.index)
                    parents.append(parent_index.setdefault(parent, len(parent_index)))
                ids.append(self.index[key])
            origins.extend(ids[:-1])
            successors.extend(ids[1:])
            chosen.extend(tape["actions"])
        if preserve_parent:
            for parent, index in parent_index.items():
                key = (0, *parent)
                if key not in self.index:
                    self.index[key] = len(self.index)
                    parents.append(index)
        self.parents = np.asarray(parents)
        self.parent_keys = list(parent_index)
        super().__init__(origins, successors, chosen, len(self.index), actions)

    def keys(self, position, yaw):
        coarse = pose_key(position, yaw, 100)
        fine = fine_key(position, yaw)
        centers = np.asarray(coarse)[:, :2] * 100
        use_fine = (np.linalg.norm(centers[:, None] - self.points[None], axis=-1) <= self.radius).any(axis=1)
        keys = [(1, *child) if refine else (0, *parent)
                for parent, child, refine in zip(coarse, fine, use_fine, strict=True)]
        return keys, coarse

    def lookup(self, xy, yaw):
        keys, coarse = self.keys(np.asarray(xy)[None], np.asarray([yaw]))
        return self.index.get(keys[0], self.index.get((0, *coarse[0]), -1))


class ParentBackoff(TransitionGraph):
    def __init__(self, graph, parents):
        origins, actions = np.divmod(graph.rows, graph.actions)
        super().__init__(origins, graph.successors, actions, graph.size, graph.actions)
        self.parents = parents
        self.parent_rows = parents[origins] * graph.actions + actions
        self.parent_counts = np.bincount(self.parent_rows, minlength=(parents.max() + 1) * graph.actions)

    def action_values(self, value):
        local = super().action_values(value)
        total = np.bincount(self.parent_rows, weights=value[self.successors], minlength=len(self.parent_counts))
        parent = (total / np.maximum(self.parent_counts, 1)).reshape(-1, self.actions)
        return np.where(self.counts.reshape(local.shape) > 0, local, parent[self.parents])


class AdaptiveArrivalEvents(ArrivalEvents):
    def __init__(self, model, packets, *, backoff=False):
        super().__init__(model, packets)
        self.backoff = backoff

    def graph(self, points, *, radii=200):
        graph, flags = super().graph(points, radii=radii)
        if self.backoff:
            parents = self.model.parents
            terminal_parents = np.arange(graph.size - self.model.size) + parents.max() + 1
            graph = ParentBackoff(graph, np.r_[parents, terminal_parents])
        return graph, flags

"""Model a physical first-arrival event on each archived transition."""
import numpy as np

from pose_control import TransitionGraph


def labels(position, points, radius=200):
    inside = np.linalg.norm(np.asarray(position)[:, None, :2] - np.asarray(points)[None], axis=2) <= radius
    if np.any(inside.sum(axis=1) > 1):
        raise ValueError("Overlapping arrival regions")
    return np.where(inside.any(axis=1), inside.argmax(axis=1), -1)


class ArrivalEvents:
    def __init__(self, pose_model, packets, *, heading_support=None):
        self.model = pose_model
        self.origin = np.concatenate([tape["position"][:-1, :2] for tape in packets])
        self.successor = np.concatenate([tape["position"][1:, :2] for tape in packets])
        if len(self.origin) != len(pose_model.rows):
            raise ValueError("Event positions must match graph transitions")
        self.synthetic = None
        if heading_support is not None:
            rows = list(heading_support.synthetic(pose_model.index, pose_model.actions))
            if rows:
                origins, actions, successors, xy, next_xy = map(np.asarray, zip(*rows, strict=True))
                self.synthetic = origins * pose_model.actions + actions, successors, xy, next_xy

    def graph(self, points, *, radii=200):
        origins = labels(self.origin, points, radii)
        successors = labels(self.successor, points, radii)
        use = origins < 0
        size = self.model.size
        rows = self.model.rows[use]
        to = np.where(successors[use] < 0, self.model.successors[use], size + successors[use])
        flags = np.r_[np.full(size, -1), 0, 1]
        if self.synthetic is not None:
            synthetic_rows, dest, xy, next_xy = self.synthetic
            outside = labels(xy, points, radii) < 0
            crossed = labels(next_xy[outside], points, radii)
            unresolved = size + 2
            reachable = np.where(dest[outside] < 0, unresolved, dest[outside])
            rows = np.r_[rows, synthetic_rows[outside]]
            to = np.r_[to, np.where(crossed < 0, reachable, size + crossed)]
            flags = np.r_[flags, -1]
        graph = TransitionGraph(rows // self.model.actions, to, rows % self.model.actions,
                                len(flags), self.model.actions)
        return graph, flags

    def solve(self, points, choice, horizon=128, *, arrival_slack=False, target_radius=200):
        radii = [200, 200]
        radii[choice] = target_radius
        graph, flags = self.graph(points, radii=radii)
        _, values = graph.solve_regions(flags, choice, horizon, arrival_slack=arrival_slack)
        return graph, values

    def belief_action(self, belief, graph, continuation):
        estimate = belief @ graph.action_values(continuation)[:self.model.size]
        action = int(estimate.argmax())
        return action if estimate[action] > 0 else -1

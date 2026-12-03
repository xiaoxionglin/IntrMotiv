"""Model a physical first-arrival event on each archived transition."""
import numpy as np

from pose_control import TransitionGraph


def labels(position, points, radius=200):
    inside = np.linalg.norm(np.asarray(position)[:, None, :2] - np.asarray(points)[None], axis=2) <= radius
    if np.any(inside.sum(axis=1) > 1):
        raise ValueError("Overlapping arrival regions")
    return np.where(inside.any(axis=1), inside.argmax(axis=1), -1)


class ArrivalEvents:
    def __init__(self, pose_model, packets):
        self.model = pose_model
        self.origin = np.concatenate([tape["position"][:-1, :2] for tape in packets])
        self.successor = np.concatenate([tape["position"][1:, :2] for tape in packets])
        if len(self.origin) != len(pose_model.rows):
            raise ValueError("Event positions must match graph transitions")

    def graph(self, points):
        origins = labels(self.origin, points)
        successors = labels(self.successor, points)
        use = origins < 0
        size = self.model.size
        rows = self.model.rows[use]
        to = np.where(successors[use] < 0, self.model.successors[use], size + successors[use])
        graph = TransitionGraph(rows // self.model.actions, to, rows % self.model.actions,
                                size + 2, self.model.actions)
        flags = np.r_[np.full(size, -1), 0, 1]
        return graph, flags

    def solve(self, points, choice, horizon=128, *, arrival_slack=False):
        graph, flags = self.graph(points)
        _, values = graph.solve_regions(flags, choice, horizon, arrival_slack=arrival_slack)
        return graph, values

    def belief_action(self, belief, graph, continuation):
        estimate = belief @ graph.action_values(continuation)[:self.model.size]
        action = int(estimate.argmax())
        return action if estimate[action] > 0 else -1

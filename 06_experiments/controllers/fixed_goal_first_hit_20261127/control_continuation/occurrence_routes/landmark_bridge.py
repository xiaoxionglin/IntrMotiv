"""Value a candidate edge by finite-horizon access to discovered occurrences."""
from collections import defaultdict

import numpy as np

from pose_support import predecessors, reachable


def spread(points, count=4):
    """Choose distinct visual landmark occurrences with spatial separation."""
    points = list(dict.fromkeys(points))
    if len(points) <= count:
        return points
    position = np.asarray(points)[:, :2]
    selected = [0]
    distance = np.full(len(points), np.inf)
    while len(selected) < count:
        distance = np.minimum(distance, np.linalg.norm(position - position[selected[-1]], axis=1))
        distance[selected] = -1
        selected.append(int(distance.argmax()))
    return [points[i] for i in selected]


class LandmarkBridge:
    """Count bounded paths from query starts to occurrence anchors through one edge."""

    def __init__(self, nodes, edges, starts, anchors, horizon=128, discount=None):
        self.index = {node: i for i, node in enumerate(nodes)}
        self.horizon = horizon
        if discount is not None and not 0 < discount < 1:
            raise ValueError("Expected a time discount strictly between zero and one")
        self.discount = discount
        back = predecessors(*zip(*edges)) if edges else defaultdict(set)
        forward = predecessors(*zip(*((b, a) for a, b in edges))) if edges else defaultdict(set)
        self.from_start = np.full((len(starts), len(nodes)), horizon + 1, dtype=np.int16)
        self.to_anchor = np.full((len(nodes), len(anchors)), horizon + 1, dtype=np.int16)
        for i, start in enumerate(starts):
            for node, d in reachable(forward, {start}, set(), horizon).items():
                self.from_start[i, self.index[node]] = d
        for i, anchor in enumerate(anchors):
            for node, d in reachable(back, {anchor}, set(), horizon).items():
                self.to_anchor[self.index[node], i] = d
        self.direct = self.from_start[:, [self.index[a] for a in anchors]]
        self.unsolved = self.direct > horizon
        if discount is not None:
            self.discounted = discount ** np.arange(horizon + 2)
            self.discounted[-1] = 0

    def gain(self, origin, successor):
        if origin not in self.index or successor not in self.index:
            return 0
        via = self.from_start[:, self.index[origin], None] + 1 + self.to_anchor[self.index[successor]][None]
        if self.discount is None:
            return int(np.count_nonzero(self.unsolved & (via <= self.horizon)))
        improved = np.minimum(self.direct, via)
        return float((self.discounted[improved] - self.discounted[self.direct]).sum())

"""Predict task-free value from local action effects without seeing the successor."""
from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from bridge_value import BridgeValue
from pose_support import pose_key

WIDTH = 100
ACTIONS = 5


def local_motion(origin, successor):
    """Express displacement in the origin's coordinate frame."""
    heading = np.deg2rad(origin[..., 2])
    c, s = np.cos(heading), np.sin(heading)
    dx, dy = (successor[..., :2] - origin[..., :2]).T
    return np.column_stack((c * dx + s * dy, -s * dx + c * dy,
                            (successor[..., 2] - origin[..., 2] + 180) % 360 - 180))


def apply_motion(origin, motion):
    angle = np.deg2rad(origin[..., 2])
    c, s = np.cos(angle), np.sin(angle)
    dx, dy, yaw = motion.T
    return origin + np.stack((c * dx - s * dy, s * dx + c * dy, yaw), axis=-1)


def key(poses):
    return pose_key(poses[:, :2], poses[:, 2], WIDTH)


def distance_features(poses):
    angle = np.deg2rad(poses[:, 2])
    return np.column_stack((poses[:, :2], WIDTH * np.cos(angle), WIDTH * np.sin(angle)))


def probabilities(utilities):
    positions = utilities == utilities.max()
    return positions.astype(float) / positions.sum()


class BridgeActions:
    def __init__(self, packets, neighbors=16):
        self.neighbors = neighbors
        origin, successor, actions, edges = [], [], [], []
        for tape in packets:
            poses = np.column_stack((tape["position"][:, :2], tape["rotation"][:, 1]))
            states = key(poses)
            edges.extend(zip(states, states[1:]))
            origin.append(poses[:-1])
            successor.append(poses[1:])
            actions.append(tape["actions"])
        origin, successor, actions = map(np.concatenate, (origin, successor, actions))
        self.bridge = BridgeValue(sorted({s for pair in edges for s in pair}), edges)
        self.counts = Counter(zip([a for a, _ in edges], map(int, actions)))
        motion = local_motion(origin, successor)
        self.local_models = {}
        for a in range(ACTIONS):
            selected = actions == a
            self.local_models[a] = (cKDTree(distance_features(origin[selected])), motion[selected])

    def gain(self, u, v):
        if u not in self.bridge.index:
            return 0
        if v not in self.bridge.index:
            return self.bridge.ancestry_size(u)
        return self.bridge.gain(u, v)

    def estimate(self, pose, origin):
        x = distance_features(pose[None])[0]
        expected = np.zeros(ACTIONS)
        for action, (index, motion) in self.local_models.items():
            if not len(motion):
                continue
            _, idx = index.query(x, k=min(len(motion), self.neighbors))
            predicted = key(apply_motion(pose, motion[np.atleast_1d(idx)]))
            expected[action] = np.mean([self.gain(origin, dest) for dest in predicted])
        return expected

    def policies(self, pose):
        origin = key(pose[None])[0]
        counts = np.asarray([self.counts[origin, a] for a in range(ACTIONS)])
        least = probabilities(-counts)
        expected = self.estimate(pose, origin) if origin in self.bridge.index else np.zeros(ACTIONS)
        bridge = probabilities(expected) if expected.max() > 0 else least
        return dict(uniform=np.full(ACTIONS, 1 / ACTIONS), least_count=least, bridge=bridge)

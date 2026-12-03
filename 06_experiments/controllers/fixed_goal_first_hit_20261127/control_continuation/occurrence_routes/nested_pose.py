"""Use fine pose cells with parent transition estimates for missing actions."""
import numpy as np

from pose_control import PoseModel
from pose_support import pose_key


def fine_key(position, yaw):
    return pose_key(np.asarray(position)[:, :2] + 25, np.asarray(yaw), 50)


class NestedPose(PoseModel):
    def __init__(self, packets, *, backoff=True):
        shifted = []
        for tape in packets:
            position = np.asarray(tape["position"], dtype=float).copy()
            position[:, :2] += 25
            shifted.append(dict(tape, position=position))
        super().__init__(shifted, width=50)
        self.position -= 25
        self.backoff = backoff
        keys = np.asarray(list(self.index))
        parent = np.column_stack((keys[:, :2] // 2, keys[:, 2]))
        parents, self.parent_of = np.unique(parent, axis=0, return_inverse=True)
        origins, action = np.divmod(self.rows, self.actions)
        self.parent_rows = self.parent_of[origins] * self.actions + action
        self.parent_counts = np.bincount(self.parent_rows, minlength=len(parents) * self.actions)

    def action_values(self, value):
        local = super().action_values(value)
        if not self.backoff:
            return local
        total = np.bincount(self.parent_rows, weights=value[self.successors], minlength=len(self.parent_counts))
        fallback = (total / np.maximum(self.parent_counts, 1)).reshape(-1, self.actions)
        return np.where(self.counts.reshape(local.shape) > 0, local, fallback[self.parent_of])

    def lookup(self, xy, yaw, remaining, policy):
        key = fine_key(np.asarray(xy)[None], np.asarray([yaw]))[0]
        index = self.index.get(key)
        return -1 if index is None else int(policy[remaining, index])

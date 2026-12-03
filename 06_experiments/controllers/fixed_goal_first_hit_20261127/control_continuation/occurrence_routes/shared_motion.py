"""Transport a measured primitive across headings within its source cell."""
from collections import defaultdict

import numpy as np

from bridge_actions import apply_motion, local_motion
from pose_support import pose_key
from shared_turns import SharedTurns


class SharedMotion(SharedTurns):
    def __init__(self, packets, **kwargs):
        packets = tuple(packets)
        super().__init__(packets, **kwargs)
        cells = defaultdict(list)
        hops = set()
        for tape in packets:
            poses = np.column_stack((tape["position"][:, :2], tape["rotation"][:, 1]))
            keys = pose_key(poses[:, :2], poses[:, 2], self.width)
            motions = local_motion(poses[:-1], poses[1:])
            for pose, source, successor, action, motion in zip(
                poses[:-1], keys[:-1], keys[1:], tape["actions"], motions, strict=True,
            ):
                cells[(*source[:2], int(action))].append((pose[:2], motion))
                hops.add((source[:2], successor[:2]))
        cells = {key: tuple(np.stack(part) for part in zip(*samples)) for key, samples in cells.items()}

        rows, destinations, mass = [], [], []
        reserved = set(self.turn_rows)
        for state, (x, y, yaw) in enumerate(self.index):
            for action in range(self.actions):
                row = state * self.actions + action
                if self.counts[row] or row in reserved or (x, y, action) not in cells:
                    continue
                position, motions = cells[x, y, action]
                # The sample's position is in the same cell as the query. Rotate
                # its measured local motion without changing that sub-cell offset.
                origins = np.column_stack((position, np.full(len(position), yaw * 15)))
                projected = apply_motion(origins, motions)
                predicted = pose_key(projected[:, :2], projected[:, 2], self.width)
                for dest in predicted:
                    if dest[:2] != (x, y) and ((x, y), dest[:2]) in hops and dest in self.index:
                        rows.append(row)
                        destinations.append(self.index[dest])
                        mass.append(1 / len(predicted))
        self.motion_rows = np.asarray(rows, dtype=int)
        self.motion_destinations = np.asarray(destinations, dtype=int)
        self.motion_mass = np.asarray(mass)

    def action_values(self, value):
        original = super().action_values(value)
        motion = np.bincount(self.motion_rows, weights=self.motion_mass * value[self.motion_destinations],
                             minlength=self.size * self.actions)
        return original + motion.reshape(original.shape)

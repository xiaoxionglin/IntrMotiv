"""Extend missing pose-action rows with demonstrated in-place turn effects."""
import numpy as np
from scipy.sparse import csr_matrix

from pose_control import PoseModel


class SharedTurns(PoseModel):
    def __init__(self, packets, **kwargs):
        super().__init__(packets, **kwargs)
        keys = np.asarray(list(self.index))
        origins, actions = np.divmod(self.rows, self.actions)
        stationary = np.all(keys[origins, :2] == keys[self.successors, :2], axis=1)
        offset = (keys[self.successors, 2] - keys[origins, 2]) % 24
        is_turn = stationary & (offset != 0)
        counts = np.bincount(actions[is_turn] * 24 + offset[is_turn],
                             minlength=self.actions * 24).reshape(self.actions, 24)
        self.turn_probability = counts / np.maximum(np.bincount(actions, minlength=self.actions), 1)[:, None]

        rows, destinations, mass = [], [], []
        for row in np.flatnonzero(self.counts == 0):
            state, action = divmod(int(row), self.actions)
            x, y, yaw = keys[state]
            for delta in np.flatnonzero(self.turn_probability[action]):
                dest = self.index.get((x, y, (yaw + delta) % 24))
                if dest is not None:
                    rows.append(row)
                    destinations.append(dest)
                    mass.append(self.turn_probability[action, delta])
        self.turn_rows = np.asarray(rows, dtype=int)
        self.turn_destinations = np.asarray(destinations, dtype=int)
        self.turn_mass = np.asarray(mass)

    def action_values(self, value):
        observed = super().action_values(value)
        turn = np.bincount(self.turn_rows, weights=self.turn_mass * value[self.turn_destinations],
                           minlength=self.size * self.actions)
        return observed + turn.reshape(observed.shape)

    def extend_filter(self, localizer):
        """Return the witnessed filter kernels with missing turn columns filled."""
        if self.index != localizer.index:
            raise ValueError("Planning graph and visual filter must use the same pose index")
        origins, actions = np.divmod(self.turn_rows, self.actions)
        kernels = []
        for action, matrix in enumerate(localizer.transitions):
            use = actions == action
            addition = csr_matrix((self.turn_mass[use], (self.turn_destinations[use], origins[use])),
                                  shape=matrix.shape)
            kernels.append(matrix + addition)
        return kernels

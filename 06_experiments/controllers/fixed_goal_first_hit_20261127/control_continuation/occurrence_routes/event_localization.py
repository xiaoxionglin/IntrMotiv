"""Diagnose localization vs. model support on executed first-arrival policies."""
import numpy as np

from pose_support import pose_key


def known_index(model, xy, yaw):
    key, = pose_key(np.asarray(xy)[None], np.asarray([yaw]), model.width)
    return model.index.get(key, -1)


def pose_decision(action_values, node):
    if node < 0:
        return -1
    row = action_values[node]
    return int(row.argmax()) if row.max() > 0 else -1


class LocalizationTrace:
    def __init__(self, model):
        self.model = model
        self.cells = np.asarray(list(model.index))[:, :2]
        self.rows = []

    def observe(self, xy, yaw, belief, action_values, actual_action, fallback):
        node = known_index(self.model, xy, yaw)
        cell = np.floor(np.asarray(xy) / self.model.width + 0.5).astype(int)
        spatial_mass = float(belief[(self.cells == cell).all(axis=1)].sum())
        if node < 0:
            row = dict(status="unknown", exact_mass=0., spatial_mass=spatial_mass,
                       fallback=bool(fallback))
        else:
            q = action_values[node]
            best = float(q.max())
            row = dict(status="supported" if best > 0 else "no_route",
                       exact_mass=float(belief[node]), spatial_mass=spatial_mass,
                       fallback=bool(fallback), value=best, regret=best - float(q[actual_action]))
        self.rows.append(row)

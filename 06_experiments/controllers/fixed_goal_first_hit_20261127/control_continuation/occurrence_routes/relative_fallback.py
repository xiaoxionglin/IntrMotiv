"""Goal-relative short-horizon control when an occurrence graph has no route."""
import numpy as np


def rotate(xy, yaw):
    cosine, sine = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    x, y = np.moveaxis(xy, -1, 0)
    return np.stack((cosine * x - sine * y, sine * x + cosine * y), axis=-1)


def visual_fallback(motor, pose_key, graph_values, target, remaining):
    """Apply the local fallback where the most likely visual pose lacks a route."""
    location = 100 * np.asarray(pose_key[:2])
    if graph_values.max() > 0 or np.linalg.norm(location - target) > 300:
        return -1
    return motor.action(location, 15 * pose_key[2], target, remaining)


class RelativeFallback:
    def __init__(self, displacement, yaw_change):
        self.displacement = np.asarray(displacement, dtype=float)
        self.yaw_change = np.asarray(yaw_change, dtype=float)

    @classmethod
    def from_tapes(cls, tapes, actions):
        chosen = np.concatenate([tape["actions"] for tape in tapes])
        yaw = np.concatenate([tape["rotation"][:-1, 1] for tape in tapes])
        next_yaw = np.concatenate([tape["rotation"][1:, 1] for tape in tapes])
        delta = np.concatenate([np.diff(tape["position"][:, :2], axis=0) for tape in tapes])
        body = rotate(delta, -yaw)
        change = (next_yaw - yaw + 180) % 360 - 180
        return cls([np.median(body[chosen == a], axis=0) for a in range(actions)],
                   [np.median(change[chosen == a]) for a in range(actions)])

    def action(self, position, yaw, target, remaining, radius=200):
        """Return the first primitive of the best short route, or -1."""
        if remaining <= 0:
            return -1
        distance = np.linalg.norm(target - position)
        if distance <= radius:
            return -1

        # The zero-turn case enumerates all possible first primitives.
        prefixes = [(position, yaw, 0, -1)]
        for turn in dict.fromkeys((int(self.yaw_change.argmin()), int(self.yaw_change.argmax()))):
            step = abs(self.yaw_change[turn])
            if step == 0:
                continue
            current, heading = position, yaw
            turns = min(remaining - 1, int(np.ceil(360 / step)) - 1)
            for count in range(1, turns + 1):
                current = current + rotate(self.displacement[turn], heading)
                heading += self.yaw_change[turn]
                prefixes.append((current, heading, count, turn))
                if np.linalg.norm(target - current) <= radius:
                    break

        best = (True, distance, 0, -1)
        for current, heading, count, turn in prefixes:
            if count and np.linalg.norm(target - current) <= radius:
                best = min(best, (False, count, 0, turn))
                continue
            endpoints = current + rotate(self.displacement, heading)
            for action, error in enumerate(np.linalg.norm(endpoints - target, axis=1)):
                first = action if count == 0 else turn
                score = (False, count + 1, error, first) if error <= radius else (
                    True, error, count + 1, first)
                best = min(best, score)
        return best[-1]

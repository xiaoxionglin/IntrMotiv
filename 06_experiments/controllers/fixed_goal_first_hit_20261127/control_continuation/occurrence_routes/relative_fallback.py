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


def add_local_arrivals(expected, belief, graph_values, arrival_steps, remaining, observations=None):
    """Blend local predictions for empty routes and, optionally, unsampled actions."""
    slack = np.maximum(remaining + 1 - arrival_steps, 0) / 129
    empty = graph_values.max(axis=1) <= 0
    eligible = empty[:, None] if observations is None else empty[:, None] | (observations == 0)
    return expected + belief @ (slack * eligible)


def complete_action_values(expected, belief, q, keys, target, rival, motor, cache, remaining, *, repeat,
                           observations=None):
    eligible = q.max(axis=1) <= 0
    if observations is not None:
        eligible |= (observations == 0).any(axis=1)
    eligible = np.flatnonzero((belief > 0) & eligible)
    local_ids = []
    for node in eligible:
        key = keys[node]
        xy = key[:2] * 100
        if np.linalg.norm(xy - target) > 300:
            continue
        if node not in cache:
            cache[node] = motor.arrival_steps(xy, 15 * key[2], target, rival, repeat=repeat)
        local_ids.append(node)
    if not local_ids:
        return expected
    arrivals = np.stack([cache[node] for node in local_ids])
    counts = None if observations is None else observations[local_ids]
    return add_local_arrivals(expected, belief[local_ids], q[local_ids], arrivals, remaining, counts)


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

    def candidates(self, position, yaw, target, remaining, radius, rival=None, *, repeat=False):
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
                if rival is not None and np.linalg.norm(rival - current) <= radius:
                    break
                prefixes.append((current, heading, count, turn))
                if np.linalg.norm(target - current) <= radius:
                    break

        for current, heading, count, turn in prefixes:
            if count and np.linalg.norm(target - current) <= radius:
                yield turn, count, 0
                continue
            endpoints = current + rotate(self.displacement, heading)
            for action, error in enumerate(np.linalg.norm(endpoints - target, axis=1)):
                if rival is not None and np.linalg.norm(endpoints[action] - rival) <= radius:
                    continue
                first = action if count == 0 else turn
                yield first, count + 1, error
                if not repeat or error <= radius or error >= np.linalg.norm(current - target):
                    continue
                point = endpoints[action]
                angle = heading + self.yaw_change[action]
                for time in range(count + 2, remaining + 1):
                    point = point + rotate(self.displacement[action], angle)
                    angle += self.yaw_change[action]
                    distance = np.linalg.norm(point - target)
                    if distance >= error or (rival is not None and np.linalg.norm(point - rival) <= radius):
                        break
                    yield first, time, distance
                    if distance <= radius:
                        break
                    error = distance

    def action(self, position, yaw, target, remaining, radius=200):
        """Return the first primitive of the best short route, or -1."""
        distance = np.linalg.norm(target - position)
        if remaining <= 0 or distance <= radius:
            return -1
        best = (True, distance, 0, -1)
        for action, time, error in self.candidates(position, yaw, target, remaining, radius):
            score = (False, time, error, action) if error <= radius else (True, error, time, action)
            best = min(best, score)
        return best[-1]

    def arrival_steps(self, position, yaw, target, rival, horizon=128, radius=200, *, repeat=False):
        """Return the earliest modeled entry time conditional on each first act."""
        times = np.full(len(self.displacement), np.inf)
        if np.linalg.norm(position - target) <= radius or np.linalg.norm(position - rival) <= radius:
            return times
        for action, time, error in self.candidates(position, yaw, target, horizon, radius, rival, repeat=repeat):
            if error <= radius:
                times[action] = min(times[action], time)
        return times

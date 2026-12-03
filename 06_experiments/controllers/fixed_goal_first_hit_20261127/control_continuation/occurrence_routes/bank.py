"""Use identical reward-free route rows for identity and occurrence commands."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Transform:
    active: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, feature, *, balance=False):
        scale = np.std(feature, axis=0, dtype=np.float64)
        active = scale > 1e-8
        if not active.any():
            raise ValueError("No varying observation channels")
        norm = np.sqrt(active.sum()) if balance else 1
        return cls(active, feature[:, active].mean(axis=0, dtype=np.float64), scale[active] * norm)

    def apply(self, feature):
        return (np.asarray(feature)[..., self.active] - self.center) / self.scale


class OccurrenceBank:
    def __init__(self, packets, route_class):
        packets = list(packets)
        if any(len(p["actions"]) + 1 != len(p["winner"]) for p in packets):
            raise ValueError("Missing recorded successor at a tape boundary")

        def stack(name, offset):
            return np.concatenate([p[name][offset] for p in packets], axis=0)

        before, after = slice(None, -1), slice(1, None)
        sensor = stack("sensor", before)
        self.origin = Transform.fit(sensor)
        self.next_sensor = stack("sensor", after)
        self.next_logits = stack("logits", after)
        self.next_position = stack("position", after)[:, :2]
        self.winner = stack("winner", after)
        self.terminal = np.concatenate([np.arange(len(p["actions"])) == len(p["actions"]) - 1
                                        for p in packets])
        self.endpoint_sensor = Transform.fit(self.next_sensor, balance=True)
        self.endpoint_logits = Transform.fit(self.next_logits, balance=True)
        self.endpoints = self.observation(self.next_sensor, self.next_logits)
        self.routes = route_class(self.origin.apply(sensor), stack("state", before),
                                  stack("actions", slice(None)), self.winner, self.terminal, 16)
        self.identity_times = self.routes.times

    def observation(self, sensor, logits):
        return np.concatenate((self.endpoint_sensor.apply(sensor), self.endpoint_logits.apply(logits)), axis=-1)

    def label(self, targets, choice, mode):
        if mode == "physical":
            return np.linalg.norm(self.next_position - targets[choice]["position"], axis=1) <= 200
        if mode != "sensory":
            raise ValueError(f"Unknown occurrence representation {mode}")
        exemplars = np.stack([self.observation(t["sensor"], t["logits"]) for t in targets])
        distances = np.linalg.norm(self.endpoints[:, None] - exemplars[None], axis=-1)
        # Exact ties carry no evidence of either endpoint.
        return distances[:, choice] < distances[:, 1 - choice]

"""First-arrival planning with empirical two-action fragments."""
import numpy as np

from pose_control import PoseModel
from pose_support import pose_key, zone


class FragmentGraph(PoseModel):
    def __init__(self, packets, **kwargs):
        packets = tuple(packets)
        super().__init__(packets, **kwargs)
        self.word_count = self.actions ** 2
        rows, intermediate, destination = [], [], []
        for tape in packets:
            nodes = np.asarray([self.index[key] for key in
                                pose_key(tape["position"], tape["rotation"][:, 1], self.width)])
            actions = np.asarray(tape["actions"])
            rows.extend(nodes[:-2] * self.word_count + actions[:-1] * self.actions + actions[1:])
            intermediate.extend(nodes[1:-1])
            destination.extend(nodes[2:])
        self.fragment_rows = np.asarray(rows, dtype=int)
        self.intermediate = np.asarray(intermediate, dtype=int)
        self.destination = np.asarray(destination, dtype=int)
        self.fragment_counts = np.bincount(self.fragment_rows, minlength=self.size * self.word_count)

    def fragment_values(self, continuation, flags, choice):
        first = flags[self.intermediate]
        result = np.where(first != -1, first == choice, continuation[self.destination])
        summed = np.bincount(self.fragment_rows, weights=result, minlength=len(self.fragment_counts))
        return (summed / np.maximum(self.fragment_counts, 1)).reshape(self.size, self.word_count)

    def solve_fragments(self, points, choice, horizon=128):
        """Return primitive indices followed by two-action words in lexical order."""
        flags = zone(self.position, points, self.width, choice)
        values = np.zeros((horizon + 1, self.size))
        values[0] = flags == choice
        decision = np.full(values.shape, -1, dtype=np.int16)
        states = np.arange(self.size)
        active = flags == -1
        for remaining in range(1, horizon + 1):
            estimate = self.action_values(values[remaining - 1])
            if remaining >= 2:
                options = self.fragment_values(values[remaining - 2], flags, choice)
                estimate = np.column_stack((estimate, options))
            chosen = estimate.argmax(axis=1)
            scores = estimate[states, chosen]
            use = active & (scores > 0)
            decision[remaining, use] = chosen[use]
            values[remaining] = np.where(active, scores, flags == choice)
        return decision, values

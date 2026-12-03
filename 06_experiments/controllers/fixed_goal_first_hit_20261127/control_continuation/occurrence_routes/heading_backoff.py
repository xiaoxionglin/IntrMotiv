"""Reward-free local action support in adjacent heading bins."""
from collections import Counter, defaultdict

from pose_support import pose_key


class HeadingBackoff:
    def __init__(self, packets, width=100):
        self.width = width
        self.nodes = set()
        self.rows = defaultdict(Counter)
        self.samples = defaultdict(list)
        for tape in packets:
            keys = pose_key(tape["position"], tape["rotation"][:, 1], width)
            self.nodes.update(keys)
            positions = tape["position"][:, :2]
            for origin, action, successor, xy, next_xy in zip(
                    keys[:-1], tape["actions"], keys[1:], positions[:-1], positions[1:], strict=True):
                row = origin, int(action)
                self.rows[row][successor] += 1
                self.samples[row].append((successor, xy, next_xy))
        self.cells = {node[:2] for node in self.nodes}

    def status(self, origin, action):
        if (origin, action) in self.rows:
            return "observed"
        if origin[:2] not in self.cells:
            return "absent_cell"
        return "missing_action" if origin in self.nodes else "absent_heading"

    def outcomes(self, origin, action, *, shift_heading=False):
        witnessed = self.rows.get((origin, action))
        if witnessed:
            return witnessed
        x, y, heading = origin
        outcomes = Counter()
        for delta in (-1, 1):
            neighbor = (x, y, (heading + delta) % 24)
            for successor, count in self.rows.get((neighbor, action), {}).items():
                key = (*successor[:2], (successor[2] - delta) % 24) if shift_heading else successor
                outcomes[key] += count
        return outcomes

    def synthetic(self, index, actions):
        """Generate candidate outcomes only for unobserved rows at known poses."""
        for origin, node in index.items():
            x, y, heading = origin
            for action in range(actions):
                if (origin, action) in self.rows:
                    continue
                for delta in (-1, 1):
                    neighbor = (x, y, (heading + delta) % 24)
                    for successor, xy, next_xy in self.samples.get((neighbor, action), ()):
                        shifted = (*successor[:2], (successor[2] - delta) % 24)
                        yield node, action, index.get(shifted, -1), xy, next_xy

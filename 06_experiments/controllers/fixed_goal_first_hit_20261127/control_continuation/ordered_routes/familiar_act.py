"""Replay only the goal routes whose selection differs on certified discovery tapes."""
from pathlib import Path
import sys
from native import run
from routes import Anchor


class OrderedAnchor(Anchor):
    def priority(self, winners):
        rivals = set(winners[:-1].tolist()) & set(range(self.goals)) - {self.source}
        return len(rivals), len(winners)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "anchor_routes_20261201_r1"
    run("ordered", int(sys.argv[2]), list(map(int, sys.argv[3:])), bank_root=root, anchor_type=OrderedAnchor)

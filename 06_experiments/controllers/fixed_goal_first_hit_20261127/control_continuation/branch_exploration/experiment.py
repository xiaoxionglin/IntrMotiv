"""Fit route memory solely from certified reward-free tapes, then issue commands."""
from pathlib import Path
import sys
import json
import numpy as np

from design import BLOCKS, MOVES, POLICIES, ROUNDS, SCHEMES, actions
from fit import digest

HERE = Path(__file__).resolve().parent


def load(root, mode, block, previous):
    if mode not in POLICIES or block not in BLOCKS or previous not in range(MOVES):
        raise ValueError("Unregistered query")
    scheme = "balanced" if mode == "blind" else mode
    packets, hashes = [], []
    for parent in BLOCKS:
        start = root.parent / "independent_planner_64_20261130_r1" / f"block_{parent:02}/starts/receipt.json"
        for tape in range(ROUNDS * MOVES):
            key = tape + SCHEMES.index(scheme) * ROUNDS * MOVES
            folder = root / "tapes" / f"{parent}_{key}"
            sha = digest(folder / "tape.npz")
            receipt = json.loads((folder / "receipt.json").read_bytes())
            binding = [digest(root/"release.sha256"), digest(start), parent, key]
            if receipt != dict(binding=binding, files={"tape.npz": sha}):
                raise ValueError("Invalid discovery tape receipt")
            with np.load(folder / "tape.npz") as data:
                row = {k: data[k] for k in ("actions","winner","key")}
            expected = actions(parent, tape, scheme)
            size = len(row["actions"])
            if (size < 2 or not np.array_equal(row["actions"], expected[:size])
                    or len(row["key"]) != size+1 or len(row["winner"]) != size+1):
                raise ValueError("Discovery actions or observations differ from registration")
            packets.append(row)
            hashes.append(sha)
    return packets, hashes


def collect_all():
    from discover import run
    count = MOVES * ROUNDS
    for block in BLOCKS:
        def stream(parent, key):
            condition, tape = divmod(key, count)
            return actions(parent, tape, SCHEMES[condition])
        run(block, range(len(SCHEMES) * count), action_stream=stream)


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect_all()
    else:
        import worker
        worker.run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]),
                   list(map(int, sys.argv[4:])), panel=sys.modules[__name__])

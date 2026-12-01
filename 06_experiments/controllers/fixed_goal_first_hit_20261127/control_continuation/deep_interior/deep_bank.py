"""Authenticated 16-action approaches with seven goal-free continuations per parent."""
import hashlib
import json
from pathlib import Path

import numpy as np

from design import BLOCKS, MOVES, actions


DEPTH = 16
HORIZON = 240
NEW_TAPES = range(1, 7)
BRANCH_RELEASE = "9b8030869c78b554161e70f316d0ac19961aef48001badcc18c21b8358bd8459"
# Balanced tape 0 in branch_exploration/native.json.gz for each parent.
ARCHIVED = {34: "4cc54d1c3031d6d2a31933528d1a64f0f5bc818d76602e842815cd23350c7130",
            42: "d90877d2d6b72a3841a306bcdf0daa94d088ec2157fc76ef9bb3dbe333166ad2"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prefix(block):
    return actions(block, 0, "balanced")[:DEPTH].tolist()


def stream(block, index):
    if index == 0:
        return actions(block, 0, "balanced")
    if block not in BLOCKS or index not in NEW_TAPES:
        raise ValueError("Unregistered interior continuation")
    rng = np.random.default_rng([261216, block, index])
    suffix = rng.integers(MOVES, size=HORIZON)
    if index % 2 == 0:
        redraw = rng.random(HORIZON) < .25
        for i in range(1, HORIZON):
            if not redraw[i]:
                suffix[i] = suffix[i-1]
    return np.concatenate((prefix(block), suffix))


def collect(block, indices):
    from discover import run

    indices = list(indices)
    if (block not in BLOCKS or not indices or len(set(indices)) != len(indices)
            or any(t not in NEW_TAPES for t in indices)):
        raise ValueError("Unregistered collection shards")
    run(block, indices, action_stream=stream)


def packet(folder, binding, expected, archived=None):
    """Authenticate and check every observed transition, including the last successor."""
    path = folder / "tape.npz"
    sha = digest(path)
    if archived is not None and sha != archived:
        raise ValueError("Historical balanced tape differs")
    if json.loads((folder / "receipt.json").read_bytes()) != dict(binding=binding, files={"tape.npz":sha}):
        raise ValueError("Invalid collection receipt")
    with np.load(path) as arrays:
        row = {k: arrays[k] for k in ("actions","winner","key")}
        unknown = arrays["unknown_terminal"]
    n = DEPTH + HORIZON
    if (unknown.shape != () or bool(unknown) or len(expected) != n or
            not np.array_equal(row["actions"], expected) or row["winner"].shape != (n+1,) or
            not np.issubdtype(row["winner"].dtype, np.integer) or
            np.any((row["winner"] < 0) | (row["winner"] > 16)) or
            row["key"].shape != (n+1, 16) or row["key"].dtype != np.uint8):
        raise ValueError("Incomplete or unexpected actions, winners or sensory fingerprints")
    return row, sha


def prepared(root):
    root = Path(root)
    base = root.parent / "branch_exploration_20261201_r1"
    if digest(base/"release.sha256") != BRANCH_RELEASE:
        raise ValueError("Historical branch release differs")
    release = digest(root/"release.sha256")
    packets, hashes = [], []
    for block in BLOCKS:
        start = root.parent / "independent_planner_64_20261130_r1" / f"block_{block:02}/starts/receipt.json"
        start_sha = digest(start)
        for t in (0, *NEW_TAPES):
            directory, signature = (root, release) if t else (base, BRANCH_RELEASE)
            binding = [signature, start_sha, block, t]
            row, sha = packet(directory / "tapes" / f"{block}_{t}", binding,
                              stream(block, t), None if t else ARCHIVED[block])
            if t == 0:
                reference = row
            elif any(not np.array_equal(row[k][:DEPTH+1], reference[k][:DEPTH+1])
                     for k in ("winner","key")):
                raise ValueError("Same registered approach produced different pre-command observations")
            packets.append(row)
            hashes.append(sha)
    return packets, hashes

"""Fixed-budget, goal-free recollection at the interior with missing exploration coverage.

The base lookup keeps its routes and blind tape. A separate native worker fills
only previously missing routes and reuses the original fallback if still absent.
"""
import hashlib
from pathlib import Path

import numpy as np

import deep_bank


BASE_NAME = "deep_interior_20261201_r1"
BASE_RELEASE = "d88e9e3f183a9c5cd9b817d026548a5bf469853869a19bcd78893495da6975ad"
BASE_TAPES = "1860220311f25c4baafc5543885c63d5413747bf8d3fdd881e309986c9ba42a3"
BLOCK = 42
INDICES = range(7, 19)
HERE = Path(__file__).resolve().parent


def stream(block, index):
    """Continue the established independent per-index seeds and alternating policies."""
    if block != BLOCK or index not in INDICES:
        raise ValueError("Unregistered extra continuation")
    rng = np.random.default_rng([261216, block, index])
    suffix = rng.integers(deep_bank.MOVES, size=deep_bank.HORIZON)
    if index % 2 == 0:
        redraw = rng.random(deep_bank.HORIZON) < .25
        for i in range(1, deep_bank.HORIZON):
            if not redraw[i]:
                suffix[i] = suffix[i-1]
    return np.concatenate((deep_bank.prefix(block), suffix))


def original(root):
    base = root.parent / BASE_NAME
    if deep_bank.digest(base / "release.sha256") != BASE_RELEASE:
        raise ValueError("Unexpected baseline collection")
    packets, hashes = deep_bank.prepared(base)
    if hashlib.sha256("\n".join(hashes).encode()).hexdigest() != BASE_TAPES:
        raise ValueError("Original fourteen tapes differ from the frozen baseline")
    # Determine the recollection origin solely by missing DGs in discovery tapes.
    # This union includes the winner visible at the command instant.
    count = 1 + len(deep_bank.NEW_TAPES)
    missing = {}
    for i, block in enumerate(deep_bank.BLOCKS):
        group = packets[i*count:(i+1)*count]
        seen = np.concatenate([p["winner"][deep_bank.DEPTH:] for p in group])
        missing[block] = sorted(set(range(16)) - set(seen))
    if missing != {34: [], BLOCK: [10]}:
        raise ValueError("Original exploration no longer selects the registered missing pair")
    return packets, hashes


def collect(block, indices):
    """Collect all registered streams independent of what their earlier slots observe."""
    from discover import run

    indices = list(indices)
    if (block != BLOCK or not indices or len(set(indices)) != len(indices)
            or any(t not in INDICES for t in indices)):
        raise ValueError("Unregistered collection shards")
    original(HERE)
    run(block, indices, action_stream=stream)


def prepared(root):
    """Return original packets in order followed by slots 7..18, and their hashes."""
    root = Path(root)
    packets, hashes = original(root)
    count = 1 + len(deep_bank.NEW_TAPES)
    reference = packets[list(deep_bank.BLOCKS).index(BLOCK) * count]
    start = root.parent / "independent_planner_64_20261130_r1" / f"block_{BLOCK:02}/starts/receipt.json"
    start_sha = deep_bank.digest(start)
    release = deep_bank.digest(root / "release.sha256")
    for t in INDICES:
        row, sha = deep_bank.packet(root / "tapes" / f"{BLOCK}_{t}", [release,start_sha,BLOCK,t],
                                    stream(BLOCK,t))
        if any(not np.array_equal(row[k][:deep_bank.DEPTH+1], reference[k][:deep_bank.DEPTH+1])
               for k in ("key","winner")):
            raise ValueError("Recollected approach differs before the command")
        packets.append(row)
        hashes.append(sha)
    return packets, hashes

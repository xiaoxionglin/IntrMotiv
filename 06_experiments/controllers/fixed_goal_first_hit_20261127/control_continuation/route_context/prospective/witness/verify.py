"""Recompute all first DG winners directly from the eight certified numerical traces."""
import json
from pathlib import Path

import numpy as np

from acquire import BLOCK, HORIZON, PRIMARY_SHA, SEED, START_SHA, TAPES, actions, origin
from starts import digest


def score_tape(data, stream, receipt):
    observed, scores = data["actions"], data["scores"]
    ended = bool(data["physical_done"])
    size = len(observed)
    if (observed.ndim != 1 or not np.issubdtype(observed.dtype, np.integer) or
            not 1 <= size <= HORIZON or (not ended and size != HORIZON) or
            not np.array_equal(observed, stream[:size]) or data["physical_done"].shape != () or
            scores.shape != (size + int(not ended), 16) or not np.isfinite(scores).all() or
            str(data["signature_sha256"]) != receipt["signature_sha256"]):
        raise ValueError("Invalid motor tape, terminal boundary, or DG trace")
    for k in ("position", "rotation"):
        expected = np.asarray(receipt[k])
        values = data[k]
        if (values.shape != (len(scores), len(expected)) or not np.isfinite(values).all() or
                not np.array_equal(values[0], expected)):
            raise ValueError("Pose trace differs from the original start")
    winners = np.where(scores.max(axis=1) > 0, scores.argmax(axis=1), 16)
    if winners[0] != receipt["source"]:
        raise ValueError("The initial winner differs")
    times = [int(np.flatnonzero(winners == g)[0]) if np.any(winners == g) else None for g in range(16)]
    return dict(executed=size, physical_terminal=ended, observed_successors=len(scores)-1,
                first_winner=times)


def run(root):
    _, receipt = origin(root)
    release = digest(root / "release.sha256")
    tapes = []
    for t in TAPES:
        folder = root / "tapes" / str(t)
        evidence = digest(folder / "tape.npz")
        if json.loads((folder / "receipt.json").read_bytes()) != dict(
                binding=[release, PRIMARY_SHA, START_SHA, t], files={"tape.npz": evidence}):
            raise ValueError(f"Tape {t} differs from its release or certified start")
        with np.load(folder / "tape.npz") as data:
            row = score_tape(data, actions(t), receipt)
        tapes.append(dict(tape=t, sha256=evidence, **row))
    per_goal = {}
    for g in range(16):
        hits = [(t["first_winner"][g], t["tape"]) for t in tapes if t["first_winner"][g] is not None]
        per_goal[g] = dict(tapes_with_hit=len(hits), earliest=min(hits)[0] if hits else None,
                           earliest_tape=min(hits)[1] if hits else None)
    return dict(primary_packet_sha256=PRIMARY_SHA, source_receipt_sha256=START_SHA,
                release_sha256=release, seed=SEED, block=BLOCK, prefix=receipt["planned_prefix"],
                source=receipt["source"], signature_sha256=receipt["signature_sha256"],
                maximum_decisions_per_tape=HORIZON, total_post_prefix_actions=sum(r["executed"] for r in tapes),
                restoration_actions=len(receipt["planned_prefix"])*len(tapes), tapes=tapes,
                by_goal=per_goal)


if __name__ == "__main__":
    print(json.dumps(run(Path(__file__).resolve().parent), indent=2, allow_nan=False))

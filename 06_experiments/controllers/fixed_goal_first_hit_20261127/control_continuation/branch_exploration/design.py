"""Generate matched discovery tapes and calculate the toy's witness probabilities."""
from math import comb
import numpy as np

BLOCKS = (34, 42)
SCHEMES = ("balanced", "uniform")
POLICIES = (*SCHEMES, "blind")
MOVES = 5
ROUNDS = 2


def actions(block, tape, scheme):
    if block not in BLOCKS or scheme not in SCHEMES or tape not in range(MOVES * ROUNDS):
        raise ValueError("Unknown exploration condition")
    round_id, slot = divmod(tape, MOVES)
    first_rng = np.random.default_rng([261202, block, round_id])
    first = (first_rng.permutation(MOVES) if scheme == "balanced"
             else first_rng.integers(MOVES, size=MOVES))
    rng = np.random.default_rng([261203, block, tape])
    suffix = rng.integers(MOVES, size=255)
    if round_id:
        redraw = rng.random(255) < 0.25
        for i in range(1, len(suffix)):
            if not redraw[i]:
                suffix[i] = suffix[i-1]
    return np.concatenate(([first[slot]], suffix))


def toy(probability):
    """A five-branch graph, with an independent goal-bearing suffix per visit."""
    n = MOVES * ROUNDS
    uniform = sum(comb(n, k) * (1 / MOVES)**k * (1 - 1 / MOVES)**(n-k)
                  * (1 - (1 - probability)**k) for k in range(n + 1))
    return dict(balanced=1 - (1 - probability)**ROUNDS, uniform=uniform)


if __name__ == "__main__":
    import json
    print(json.dumps({p: toy(p) for p in (0, 0.25, 0.5, 1)}, indent=2))

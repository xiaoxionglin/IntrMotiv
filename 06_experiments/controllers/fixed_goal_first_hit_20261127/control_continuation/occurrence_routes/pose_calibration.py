"""Cross-start transition calibration for the privileged pose abstraction."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from pose_support import pose_key
from score import tapes


def transitions(tape, width):
    keys = pose_key(tape["position"], tape["rotation"][:, 1], width)
    return list(zip(keys, map(int, tape["actions"]), keys[1:]))


def fold(rows, query_block, condition_on_previous):
    fit = defaultdict(Counter)
    heldout = []
    for block, samples in rows:
        previous = None
        for origin, action, successor in samples:
            key = (origin, action, previous) if condition_on_previous else (origin, action)
            if block == query_block:
                heldout.append((key, successor))
            else:
                fit[key][successor] += 1
            previous = action
    results = dict(queries=len(heldout), known=0, known_successor=0, modal_successor=0,
                   repeated_action=0, repeated_known_successor=0, observed_mass=0.)
    for key, actual in heldout:
        predicted = fit.get(key)
        if not predicted:
            continue
        results["known"] += 1
        results["known_successor"] += int(actual in predicted)
        # Exact ties are awarded their expected accuracy under random tie breaking.
        best = max(predicted.values())
        results["modal_successor"] += (sum(v == best and k == actual for k, v in predicted.items())
                                        / sum(v == best for v in predicted.values()))
        count = predicted.total()
        results["observed_mass"] += predicted[actual] / count
        if count >= 5:
            results["repeated_action"] += 1
            results["repeated_known_successor"] += int(actual in predicted)
    return results


def run(root):
    data = list(tapes(root))
    results = []
    for width in (50, 100):
        rows = [(block, transitions(tape, width)) for block, tape in data]
        for context in (False, True):
            for block in range(32, 48):
                results.append(dict(width=width, previous_action=context, block=block,
                                    **fold(rows, block, context)))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.bank), indent=2))

"""Retrospective steering ceilings for nested partitions of matched start histories."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .field_cue_lookup import digest, read_events
from .option_dispatch import ABSENT, native_library, order_bounds, score, store


def fitting_bounds(library):
    """Certified signed-order comparisons require known outcomes on every route."""
    histories, options, goals = library.times.shape
    if not histories or goals != options or not np.isin(library.outcomes, ["initial", "hit", *ABSENT]).all():
        raise ValueError("Require a complete option vocabulary and known path outcomes")
    return order_bounds(library)


def fit_table(library, members, signed_scores, preserve_hits):
    """Choose one option per requested goal on the supplied calibration histories."""
    _, options, goals = library.times.shape
    table = list(range(goals))
    signed_total = 0
    for goal in range(goals):
        noninitial = [i for i in members if library.starts[i][0] != goal]
        if not noninitial:
            continue
        option_scores = np.zeros(options, dtype=int)
        for history in noninitial:
            source = library.starts[history][0]
            competitors = [c for c in range(goals) if c not in (goal, source)]
            option_scores += signed_scores[history, :, goal][:, competitors].sum(axis=1)
        arrivals = library.outcomes[noninitial, :, goal] == "hit"
        eligible = list(range(options))
        if preserve_hits:
            eligible = np.flatnonzero(arrivals[arrivals[:, goal]].all(axis=0)).tolist()
        counts = arrivals.sum(axis=0)
        best = max(eligible, key=lambda o: (option_scores[o], counts[o], o == goal, -o))
        table[goal] = best
        signed_total += int(option_scores[best])
    return table, signed_total


def best_assignment(library, groups, preserve_hits):
    """Maximize signed ordering exactly within each group, then prefer arrivals."""
    if len(groups) != len(library.starts):
        raise ValueError("One group required per history")
    bounds = fitting_bounds(library)
    tables = {}
    partitions = defaultdict(list)
    for history, group in enumerate(groups):
        partitions[group].append(history)
    signed_total = 0
    for members in partitions.values():
        table, subtotal = fit_table(library, members, bounds[2], preserve_hits)
        tables.update({history: table for history in members})
        signed_total += subtotal
    report = score(library, tables, bounds)
    if sum(row["FIRST_sum_lower"] for row in report["per_goal"]) != signed_total:
        raise AssertionError("Separable signed score differs from paired command comparison")
    return report


def assess(library):
    histories = range(len(library.starts))
    goals = range(library.times.shape[-1])
    direct = score(library, {i: list(goals) for i in histories}, order_bounds(library))
    partitions = {
        "command": [0] * len(histories),
        "command_and_source_DG": [source for source, _ in library.starts],
        "command_and_exact_history": list(histories),
    }
    conditions = {}
    for label, keep in (("unconstrained", False), ("preserve_each_direct_hit", True)):
        previous = direct["FIRST_lower"]
        results = {}
        for kind, groups in partitions.items():
            result = best_assignment(library, groups, keep)
            if result["FIRST_lower"] < previous:
                raise AssertionError("Finer information partition reduced witnessed ceiling")
            if keep and result["confirmed"] < direct["confirmed"]:
                raise AssertionError("A previously confirmed target arrival was lost")
            results[kind] = result
            previous = result["FIRST_lower"]
        conditions[label] = results
    return {"direct": direct, "ceilings": conditions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sources", nargs="+", type=int, required=True)
    args = parser.parse_args()
    events = read_events(args.events)
    allowed = set(args.sources)
    if len(allowed) != len(args.sources) or {k[1] for k in events} != allowed:
        raise ValueError("Declared sources must cover exactly the exported starts")
    policies = sorted({k[0] for k in events})
    store(args.output, {
        "schema": "intrmotiv/one-option-steering-ceilings/v1",
        "events_sha256": digest(args.events),
        "sources": args.sources,
        "policies": {p: assess(native_library(events, p, args.sources)) for p in policies},
    })


if __name__ == "__main__":
    main()

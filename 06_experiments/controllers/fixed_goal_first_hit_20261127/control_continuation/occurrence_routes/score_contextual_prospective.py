"""Cross-reset dispatch diagnostic on the signed physical-occurrence panel."""
import argparse
import json
from pathlib import Path

import numpy as np

from contextual_dispatch import choose_all
from relative_prospective import HORIZON, RELEASE, SEEDS, binding
from score_blind_dispatch import dispatch
from score_route_order import digest, read_packet


def load(root):
    panel = json.loads((root / "physical_panel.json").read_text())
    assert [row["goal"] for row in panel] == list(range(16))
    targets = [np.asarray([t["position"] for t in entry["targets"]]) for entry in panel]
    states, starts = [], set()
    eligible, arrival, first = (np.zeros(shape, dtype=bool) for shape in
                                ((len(SEEDS), 32), (len(SEEDS), 32, 32), (len(SEEDS), 32, 32)))
    for i, seed in enumerate(SEEDS):
        grid, fingerprints = {}, set()
        for goal in range(len(targets)):
            packet = read_packet(root / RELEASE / f"{goal}_{seed}", binding(root, goal, seed))
            baseline = [path for path in packet if path["mode"] == "union_visual"]
            assert [path["choice"] for path in baseline] == [0, 1]
            for path in baseline:
                fingerprints.add(path["start"])
                position = np.asarray(path["position"])
                assert position.shape == (HORIZON + 1, 2)
                assert len(path["actions"]) == HORIZON
                grid[goal, path["choice"]] = position
        assert len(grid) == 32
        initial = next(iter(grid.values()))[0]
        assert all(np.array_equal(initial, trace[0]) for trace in grid.values())
        fingerprint, = fingerprints
        assert fingerprint not in starts
        starts.add(fingerprint)
        states.append([*initial, 0.])
        for row in dispatch(grid, targets, initial):
            t = row["goal"] * 2 + row["choice"]
            assert row["draws"] == 32
            eligible[i, t] = True
            arrival[i, t, row["reached"]] = True
            first[i, t, row["first"]] = True
    return np.asarray(states), eligible, arrival, first


def evaluate(states, eligible, arrival, first):
    n_starts, n_targets = eligible.shape
    default = np.arange(n_targets)
    by_reset = []
    for i, initial in enumerate(states):
        use = np.arange(n_starts) != i
        goal = eligible[i]
        routes = {
            "direct": default,
            "fixed": choose_all(first[use], states[use], initial, default, None, eligible[use]),
            "nearest_two": choose_all(first[use], states[use], initial, default, 2, eligible[use]),
        }
        baseline = arrival[i, default, default]
        arms = {}
        for label, route in routes.items():
            arrived = arrival[i, default, route]
            arms[label] = dict(arrival=int((goal & arrived).sum()), first=int((goal & first[i, default, route]).sum()),
                               overrides=int((goal & (route != default)).sum()),
                               gained=int((goal & arrived & ~baseline).sum()),
                               lost=int((goal & baseline & ~arrived).sum()))
        by_reset.append(dict(eligible=int(goal.sum()), witness=int((goal & arrival[i].any(axis=1)).sum()),
                             blind_arrival=float(arrival[i, goal].mean(axis=1).sum()), arms=arms))
    return by_reset


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = args.archive.resolve()
    rows = evaluate(*load(root))
    result = dict(release=digest(root / f"{RELEASE}.sha256"),
                  by_reset={seed: row for seed, row in zip(SEEDS, rows, strict=True)})
    print(json.dumps(result, indent=2))

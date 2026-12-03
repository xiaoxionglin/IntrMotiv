"""Measure complementary arrivals and cross-reset selection of memory workers."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from endpoint_prospective import CONFIRMATION_SEEDS
from score_endpoint_memory import run as score_pair
from score_endpoint_memory_panel import MODES
from score_endpoint_prospective import read as read_original
from score_route_order import digest


def choose_worker(training, weights=None):
    """Choose one worker by historical arrival rate, then intended-first rate."""
    if not training:
        return MODES[1]
    weight = np.ones(len(training)) if weights is None else weights
    arrival = weight @ np.asarray([[row[mode]["arrival"] for mode in MODES] for row in training])
    first = weight @ np.asarray([[row[mode]["first"] for mode in MODES] for row in training])
    return max(MODES, key=lambda mode: (arrival[MODES.index(mode)], first[MODES.index(mode)], mode == MODES[1]))


def select(indexed, initial):
    rows = []
    for (seed, goal, choice), arms in indexed.items():
        training_keys = [(other, goal, choice) for other in CONFIRMATION_SEEDS
                         if other != seed and (other, goal, choice) in indexed]
        training = [indexed[key] for key in training_keys]
        static = choose_worker(training)
        if training_keys:
            # Privileged diagnostic on the reset position, using the existing 100-unit cell scale.
            distances = np.asarray([np.linalg.norm(initial[key[0]] - initial[seed]) for key in training_keys])
            nearby = choose_worker(training, np.exp(-(distances - distances.min()) / 100))
        else:
            nearby = static
        rows.append(dict(seed=seed, goal=goal, choice=choice, arms=arms, fixed_selection=static,
                         privileged_start_selection=nearby))
    return rows


def summary(rows):
    results = Counter()
    for row in rows:
        workers = row["arms"]
        found = [mode for mode in MODES if workers[mode]["arrival"]]
        found_first = [mode for mode in MODES if workers[mode]["first"]]
        fixed, nearest = (workers[row[name]] for name in ("fixed_selection", "privileged_start_selection"))
        results.update(eligible=1, union_arrival=int(bool(found)), union_first=int(bool(found_first)),
                       fixed_arrival=fixed["arrival"], fixed_first=fixed["first"],
                       privileged_start_arrival=nearest["arrival"], privileged_start_first=nearest["first"])
        for mode in MODES:
            results.update({mode: workers[mode]["arrival"], f"unique_{mode}": int(found == [mode])})
    return results


def run(root):
    panel = root / "endpoint_memory_panel.json"
    declared = json.loads(panel.read_text())
    indexed, initial = {}, {}
    points = json.loads((root / "physical_panel.json").read_text())
    for seed in CONFIRMATION_SEEDS:
        centers = [target["position"] for target in points[0]["targets"]]
        initial[seed] = np.asarray(read_original(root, 0, seed, centers)[0]["position"][0])
        for goal in range(len(points)):
            packet = score_pair(root, goal, seed)
            for path in packet["rows"]:
                if path["outcome"] == "already_inside":
                    continue
                indexed.setdefault((seed, goal, path["choice"]), {})[path["mode"]] = dict(
                    arrival=int(path["target_arrived"]), first=int(path["outcome"] == "intended_first"))
    rows = select(indexed, initial)
    pooled = summary(rows)
    assert pooled["eligible"] == 242
    assert all(pooled[mode] == declared["pooled"][mode]["own_arrival"] for mode in MODES)
    return dict(source=digest(panel), pooled=pooled,
                by_seed={seed: summary([row for row in rows if row["seed"] == seed]) for seed in CONFIRMATION_SEEDS},
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), separators=(",", ":")))

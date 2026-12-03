"""Test whether event order and longer motor histories ground a repeated DG."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from archived_history import observation_windows
from archived_rectified import signed_uniform_tapes
from score import entry_indices, scaled

WINDOW = 64
EVENTS = 6


def ordered_events(winner, entries, window=WINDOW):
    """Describe earlier landmark entries in reverse order, with time since entry."""
    identities = np.zeros((len(entries), EVENTS, 17))
    ages = np.ones((len(entries), EVENTS))
    all_events = entry_indices(winner)
    for i, current in enumerate(entries):
        previous = all_events[(all_events < current) & (all_events >= current - window)]
        previous = previous[-EVENTS:][::-1]
        identities[i, np.arange(EVENTS), 16] = 1
        for slot, step in enumerate(previous):
            identities[i, slot, 16] = 0
            identities[i, slot, winner[step]] = 1
            ages[i, slot] = (current - step) / window
    return np.column_stack((identities.reshape(len(entries), EVENTS * 17), ages))


def motor_history(actions, entries):
    """Summarize action frequencies in eight consecutive past-only windows."""
    starts = entries[:, None] - np.arange(WINDOW, 0, -1)[None]
    return np.eye(5)[actions[starts]].reshape(len(entries), 8, 8, 5).mean(axis=2).reshape(len(entries), 40)


def collect(root, manifest):
    banks = []
    for seed, tape in signed_uniform_tapes(root, manifest):
        activation = tape["scores"]
        winners = np.where(activation.max(axis=1) > 0, activation.argmax(axis=1), 16)
        entries = entry_indices(winners)
        entries = entries[entries >= WINDOW]
        actions = tape["actions"]
        banks.append(dict(seed=np.full(len(entries), seed), winner=winners[entries],
                          position=tape["position"][entries, :2],
                          events=ordered_events(winners, entries),
                          motor_blocks=motor_history(actions, entries),
                          **observation_windows(activation, actions, entries)))
    return {k: np.concatenate([bank[k] for bank in banks]) for k in banks[0]}


def score(data):
    arms = dict(current=("current",), short_history=("current", "history", "motor"),
                ordered_events=("current", "events"),
                events_and_motor=("current", "events", "motor_blocks"))
    results = []
    for winner in range(16):
        mask = data["winner"] == winner
        row = dict(goal=winner, queries=int(mask.sum()), supported=0,
                   within_100={}, within_200={})
        for seed in range(16):
            ref = np.flatnonzero(mask & (data["seed"] != seed))
            query = np.flatnonzero(mask & (data["seed"] == seed))
            if not len(ref) or not len(query):
                continue
            row["supported"] += len(query)
            position, reference = data["position"][query], data["position"][ref]
            all_distances = np.linalg.norm(reference[None] - position[:, None], axis=2)
            distances = dict(position=all_distances.min(axis=1))
            groups = {name: scaled(data[name], ref, query)
                      for name in {name for features in arms.values() for name in features}}
            for mode, keys in arms.items():
                ref_key, query_key = [np.column_stack([groups[name][side] for name in keys])
                                      for side in range(2)]
                neighbors = cKDTree(ref_key).query(query_key)[1]
                distances[mode] = np.linalg.norm(reference[neighbors] - position, axis=1)
            for radius in (100, 200):
                counts = row[f"within_{radius}"]
                for mode, d in distances.items():
                    counts[mode] = counts.get(mode, 0) + int(np.count_nonzero(d <= radius))
                counts["identity"] = counts.get("identity", 0) + float(
                    (all_distances <= radius).mean(axis=1).sum())
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uniform_root", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                          history_window=WINDOW, event_slots=EVENTS,
                          by_goal=score(collect(args.uniform_root, args.manifest))), indent=2))

"""Evaluate reset-view worker choice against sealed matched native arrivals."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from arrival_view_history import ArrivalReadout
from endpoint_prospective import CONFIRMATION_SEEDS
from score_endpoint_memory_panel import MODES


def preferred(scores):
    index = max(range(len(MODES)), key=lambda i: (scores[i], i == 1))
    return MODES[index]


def calibrate(values, outcomes, test):
    """Fit one scalar calibration per worker, omitting the complete test reset."""
    predictions = []
    for value, outcome, candidate in zip(values.T, outcomes.T, test.T, strict=True):
        model = ArrivalReadout(value[:, None], outcome)
        predictions.append(model.predict(candidate[:, None]))
    return np.stack(predictions, axis=1)


def run(selection, recordings):
    assert len({r["release"] for r in recordings}) == 1
    assert all(r["collection"] == recordings[0]["collection"] for r in recordings)
    resets = [row for record in recordings for row in record["rows"]]
    assert [row["seed"] for row in resets] == list(CONFIRMATION_SEEDS)
    assert len({r["start_sha256"] for r in resets}) == len(CONFIRMATION_SEEDS)
    values = {row["seed"]: row["values"] for row in resets}
    for scores in values.values():
        assert set(scores) == set(MODES)
        assert all(len(vector) == 32 and np.isfinite(vector).all() for vector in scores.values())
    rows = selection["rows"]
    seed = np.asarray([row["seed"] for row in rows])
    matrix = np.asarray([[values[row["seed"]][mode][2 * row["goal"] + row["choice"]] for mode in MODES]
                         for row in rows])
    truth = np.asarray([[row["arms"][mode]["arrival"] for mode in MODES] for row in rows])
    by_seed = {}
    totals = Counter()
    for held_out in CONFIRMATION_SEEDS:
        test = seed == held_out
        score = calibrate(matrix[~test], truth[~test], matrix[test])
        group = [row for row in rows if row["seed"] == held_out]
        counts = Counter(eligible=len(group))
        for row, raw_scores, fitted_scores in zip(group, matrix[test], score, strict=True):
            for name, scores in (("raw_value", raw_scores), ("calibrated_value", fitted_scores)):
                mode = preferred(scores)
                hit = row["arms"][mode]
                replay = row["arms"][MODES[1]]["arrival"]
                counts.update({f"{name}_arrival": hit["arrival"], f"{name}_first": hit["first"],
                               f"{name}_gain_vs_replay": int(hit["arrival"] and not replay),
                               f"{name}_loss_vs_replay": int(replay and not hit["arrival"]),
                               f"{name}_chose_{mode}": 1})
        by_seed[held_out] = counts
        totals.update(counts)
    assert totals["eligible"] == selection["pooled"]["eligible"]
    return dict(release=recordings[0]["release"], pooled=totals, by_seed=by_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("recordings", type=Path, nargs=2)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(args.selection.read_text()),
                         [json.loads(p.read_text()) for p in args.recordings]), indent=2))

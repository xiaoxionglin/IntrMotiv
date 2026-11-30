"""Check translation on one-decision hits using retrieved historical winner-event poses."""

import csv
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np

from score import file_hash, movement


HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parents[1] / "runtime"


def pose(row):
    return np.asarray([float(row[k]) for k in ("x", "y", "heading")])


def analyze(directory, policy):
    source = directory / "fields/first_events.csv.gz"
    # The archive receipt hashes the uncompressed original CSV; the retrieval binds its gzip.
    retrieval = json.loads((directory / "retrieval.json").read_text())
    with gzip.open(source, "rt") as stream:
        rows = [
            r
            for r in csv.DictReader(stream)
            if r["policy"] == policy and r["own_goal"] == "True"
        ]
    starts = {
        (row["source"], row["repeat"]): pose(row)
        for row in rows
        if row["outcome"] == "initial"
    }
    trials = [r for r in rows if r["source"] != r["goal"]]
    if (
        len(starts) != 48
        or len(trials) != 720
        or len({(r["source"], r["repeat"], r["goal"]) for r in trials}) != 720
    ):
        raise ValueError("Incomplete historical panel")
    events = [r for r in trials if r["outcome"] == "hit"]
    moving, turning, static, footprint = 0, 0, 0, 0
    field_status = Counter()
    for r in events:
        if r["observed_time"] != "1":
            continue
        pair = np.stack([starts[r["source"], r["repeat"]], pose(r)])
        m = movement(pair[:, :2], pair[:, 2])
        moving += m["any_xy_translation"]
        turning += m["whole_yaw_only"]
        static += m["whole_pose_static"]
        footprint += bool(r["component"])
        field_status[r["field_status"]] += 1
    declared = retrieval["outputs"]["fields/first_events.csv.gz"]
    if declared["sha256"] != file_hash(source):
        raise ValueError("Historical first-event retrieval hash differs")
    return dict(
        issued_noninitial=len(trials),
        all_hits=len(events),
        one_decision_hits=moving + turning + static,
        translated_xy=moving,
        unchanged_xy_changed_yaw=turning,
        unchanged_xy_and_yaw=static,
        first_step_inside_known_component=footprint,
        first_step_field_status=dict(field_status),
        archive_sha256=file_hash(source),
    )


if __name__ == "__main__":
    results = {
        name: analyze(RUNTIME / directory, policy)
        for name, directory, policy in (
            ("frozen_ppo", "full_original_results", "source"),
            ("finite_horizon", "full_original_results", "first_hit"),
            ("stationary", "full_stationary_results", "first_hit"),
        )
    }
    (HERE / "historical.json").write_text(json.dumps(results, indent=2) + "\n")

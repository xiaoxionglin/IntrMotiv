"""Locate each identity's first observed winner event on certified stopped paths."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hpc_runs.intrmotiv_study.spatial_contract import spatial_rate_maps
from .aggregate_evaluation import (POLICIES, file_hash, iter_certified_trial_rows,
                                   validate_completed_aggregate)
from .trace_analysis import load_field, trace_arrays


def locate_event(pose, goal, field):
    """Use canonical inclusive spatial bounds and the archive's [x,y,unit] axes."""
    grain = field["occupancy"].shape[0]
    _, visited, valid = spatial_rate_maps(pose.reshape(1, 3), np.ones((1, 1)),
                                          field["bounds"], grain)
    if not valid[0]:
        return "out_of_bounds", None
    y, x = np.argwhere(visited)[0]
    if not field["occupancy"][x, y]:
        return "unmapped_bin", None
    label = int(field["components"][x, y, goal])
    return ("mapped_component", label) if label > 0 else ("outside_half_peak", None)


def classify_path(row, goals, field):
    """One outcome per DG identity for the recorded own-command-stopped trajectory."""
    if not row["commanded"]:
        raise ValueError("Expected a command row carrying its unique path")
    if row["issued"]:
        pose, _, winners = trace_arrays(row, goals)
    for goal in range(goals):
        event = dict(policy=row["policy"], source=row["source"], repeat=row["repeat"],
                     command=row["command"], goal=goal, own_goal=goal == row["command"],
                     initially_at_command=row["initially_at_command"],
                     initially_at_goal=goal == row["source"], issued=row["issued"],
                     missing_reason=row.get("missing_reason"), observed_time=None,
                     x=None, y=None, heading=None, field_status=None, component=None)
        if not row["issued"]:
            event["outcome"] = "unissued"
        else:
            times = np.flatnonzero(winners[:, goal])
            if times.size:
                t = int(times[0])
                status, label = locate_event(pose[t], goal, field)
                event.update(outcome="initial" if t == 0 else "hit", observed_time=t,
                             x=float(pose[t, 0]), y=float(pose[t, 1]), heading=float(pose[t, 2]),
                             field_status=status, component=label)
            elif row["physical_done"]:
                event["outcome"] = "terminal_unknown"
            elif row["elapsed"] == row["horizon"]:
                event["outcome"] = "absent_by_deadline"
            elif row["hit"]:
                event["outcome"] = "absent_before_command_stop"
            else:
                raise ValueError("Unexplained end of an issued path")
        yield event


def analyze(aggregate_path, field_audit, field_npz, output):
    """Write complete path/goal table and donor binding, retaining all map outcomes."""
    aggregate_path, field_audit, field_npz, output = map(Path, (aggregate_path, field_audit, field_npz, output))
    if output.exists():
        raise FileExistsError(output)
    input_paths = [aggregate_path, field_audit, field_npz]
    hashes = {str(p.resolve()): file_hash(p) for p in input_paths}
    aggregate = json.loads(aggregate_path.read_text())
    cohort = validate_completed_aggregate(aggregate)
    identity = aggregate["identities"]
    vocab = identity["goal_vocabulary"]
    if vocab != list(range(len(vocab))):
        raise ValueError("Expected complete indexed DG vocabulary")
    audit = json.loads(field_audit.read_text())
    if (audit["all_recorded_checks_passed"] is not True
            or audit["artifacts"]["checkpoint"]["sha256"] != identity["source_checkpoint_sha256"]
            or audit["artifacts"]["source_config"]["sha256"] != identity["source_config_sha256"]):
        raise ValueError("Field audit and aggregate donor disagree")
    field = load_field(field_audit, field_npz, len(vocab))
    expected = {(p, s, r, g) for p in POLICIES for s in vocab
                for r in range(identity["config"]["repeats"]) for g in identity["observed_targets"]}
    seen, totals = set(), Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        directory = Path(tmp) / "results"
        directory.mkdir()
        csv_path = directory / "first_events.csv"
        with csv_path.open("w", newline="") as stream:
            writer = None
            for receipt in aggregate["input_receipts"]:
                for row in iter_certified_trial_rows(receipt):
                    if not row["commanded"]:
                        continue
                    key = tuple(row[k] for k in ("policy", "source", "repeat", "command"))
                    if key in seen:
                        raise ValueError("Duplicate command path")
                    seen.add(key)
                    for event in classify_path(row, len(vocab), field):
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=event)
                            writer.writeheader()
                        writer.writerow(event)
                        totals[event["outcome"]] += 1
        if expected != seen:
            raise ValueError("Incomplete declared command panel")
        if any(file_hash(p) != hashes[str(p.resolve())] for p in input_paths):
            raise ValueError("Analysis input changed during processing")
        report = dict(schema="intrmotiv/first-winner-field-arrivals/v1", input_sha256=hashes,
                      cohort=cohort, classifier_sha256=file_hash(__file__), declared_paths=len(seen),
                      unassessed_commands=sorted(set(vocab)-set(identity["observed_targets"])),
                      path_goal_outcomes=dict(totals), events_sha256=file_hash(csv_path),
                      interpretation="Component IDs are local to one goal on the frozen half-peak map. "
                                     "Incidental arrivals cover the observed interval up to command stopping.")
        (directory / "summary.json").write_text(json.dumps(report, indent=2)+"\n")
        directory.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("aggregate", "field-audit", "field-npz", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.aggregate, args.field_audit, args.field_npz, args.output)))

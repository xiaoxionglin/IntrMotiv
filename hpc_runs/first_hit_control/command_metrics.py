"""Per-goal conditional arrival times, restricted times and paired changes in FIRST.

The canonical aggregate already owns all arrival rates and policy-specific FIRST
contrasts. This supplement compares the two FIRST contrasts on the same ordered
goal pair and start. It measures time over every declared noninitial own command.
"""

import argparse
import json
from itertools import chain, product
from pathlib import Path
from statistics import median

from .aggregate_evaluation import (
    POLICIES, competing_first_records, contrast_summary, file_hash, iter_certified_trial_rows,
    validate_completed_aggregate,
)


def restricted_time(row, horizon):
    """Identification interval for min(first-arrival decision, H), measured from t=0."""
    if row is None or not row["issued"]:
        return 1, horizon  # noninitial commands only
    if row["hit"]:
        return row["hit_time"], row["hit_time"]
    if row["censored"]:
        # Terminal observation is unavailable; t=elapsed is its first possible hit.
        return row["elapsed"], horizon
    if row["elapsed"] != horizon:
        raise ValueError("Known unsuccessful own command ended before its deadline")
    return horizon, horizon


def difference(left, right):
    return left[0] - right[1], left[1] - right[0]


def index_rows(rows, goals, sources, repeats, issued_targets):
    index = {}
    for row in rows:
        key = tuple(row[k] for k in ("policy", "source", "repeat", "command", "target"))
        if key in index:
            raise ValueError(f"Duplicated native trial cell {key}")
        index[key] = {k: row[k] for k in ("issued", "hit", "censored")}
        index[key].update({k: row.get(k) for k in ("hit_time", "elapsed")})
    if not set(issued_targets) <= set(goals):
        raise ValueError("Assessed goals outside declared vocabulary")
    expected = set(product(POLICIES, sources, range(repeats), issued_targets, issued_targets))
    if set(index) != expected:
        raise ValueError("Trajectory cells differ from the declared evaluation panel")
    return index


def summarize(rows, *, goals, sources, repeats, issued_targets, horizon, bootstrap_replicates=10000):
    index = index_rows(rows, goals, sources, repeats, issued_targets)
    first = {}
    for policy in POLICIES:
        records = competing_first_records(index, policy, sources, goals, repeats, horizon)
        first[policy] = {(r["source"], r["repeat"], r["goal"], r["competitor"]): r for r in records}

    per_goal = {}
    for goal in goals:
        paired_times, paired_first = [], []
        timing = {policy: [] for policy in POLICIES}
        successful_times = {policy: [] for policy in POLICIES}
        for source in sources:
            if source == goal:
                continue
            for repeat in range(repeats):
                intervals, missing, censored = {}, False, False
                for policy in POLICIES:
                    row = index.get((policy, source, repeat, goal, goal))
                    low, high = restricted_time(row, horizon)
                    absent = row is None or not row["issued"]
                    unknown_end = bool(row and row["issued"] and row["censored"])
                    if row and row["hit"]:
                        successful_times[policy].append(row["hit_time"])
                    intervals[policy] = (low, high)
                    timing[policy].append(dict(source=source, lower=low, upper=high,
                                                missing=absent, censored=unknown_end))
                    missing |= absent
                    censored |= unknown_end
                low, high = difference(intervals["first_hit"], intervals["source"])
                paired_times.append(dict(source=source, lower=low, upper=high, missing=missing, censored=censored))
                for competitor in goals:
                    if competitor in (source, goal):
                        continue
                    key = (source, repeat, goal, competitor)
                    candidate, baseline = first["first_hit"][key], first["source"][key]
                    low, high = difference((candidate["lower"], candidate["upper"]),
                                           (baseline["lower"], baseline["upper"]))
                    paired_first.append(dict(source=source, lower=low, upper=high,
                        missing=candidate["missing"] or baseline["missing"],
                        censored=candidate["censored"] or baseline["censored"]))
        def bounds(records):
            return contrast_summary(records, sources, bootstrap_replicates=bootstrap_replicates)
        per_goal[str(goal)] = dict(goal_in_evaluated_vocabulary=goal in issued_targets,
            confirmed_arrival_times={p: dict(count=len(times), median_decisions=median(times) if times else None)
                                     for p, times in successful_times.items()},
            mean_restricted_arrival_time={p: bounds(records) for p, records in timing.items()},
            candidate_minus_source_restricted_time=bounds(paired_times),
            candidate_minus_source_FIRST=bounds(paired_first))
    return per_goal


def analyze(aggregate_path):
    aggregate_path = Path(aggregate_path)
    aggregate_hash = file_hash(aggregate_path)
    aggregate = json.loads(aggregate_path.read_text())
    cohort = validate_completed_aggregate(aggregate)
    identity = aggregate["identities"]
    goals = identity["goal_vocabulary"]
    sources = sorted(chain.from_iterable(aggregate["source_partition"]))
    receipts = aggregate["input_receipts"]
    if sources != goals or len(receipts) != len(aggregate["source_partition"]):
        raise ValueError("Expected a disjoint complete native source partition")
    for receipt, source_ids in zip(receipts, aggregate["source_partition"]):
        if receipt["source_ids"] != source_ids:
            raise ValueError("Receipt source panel differs from aggregate")
    rows = chain.from_iterable(iter_certified_trial_rows(r) for r in receipts)
    config = identity["config"]
    per_goal = summarize(rows, goals=goals, sources=sources, repeats=config["repeats"],
                         issued_targets=identity["observed_targets"], horizon=config["horizon"])
    if aggregate_hash != file_hash(aggregate_path):
        raise RuntimeError("Aggregate changed during analysis")
    return dict(schema="intrmotiv/command-time-and-ordering/v1", aggregate_sha256=aggregate_hash,
        aggregate=str(aggregate_path.resolve()), cohort_contract=cohort,
        source_checkpoint_sha256=identity["source_checkpoint_sha256"],
        fitted_checkpoint_sha256=identity["fitted_checkpoint_sha256"], horizon=config["horizon"],
        implementation_sha256={name: file_hash(Path(__file__).with_name(name)) for name in
                               ("command_metrics.py", "aggregate_evaluation.py")},
        interpretation=[
            "Confirmed-time medians condition on success. Restricted time counts known nonarrival at H.",
            "A noninitial missing trial has restricted time in [1,H]. An unknown terminal gives [elapsed,H].",
            "Negative paired time differences favor earlier candidate arrival. Positive paired FIRST differences favor greater candidate command sensitivity.",
            "Unrequested identities retain all declared comparisons and identification intervals. Compare coverage and arrival rates in canonical per_goal.csv."],
        per_goal=per_goal)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = analyze(args.aggregate)
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

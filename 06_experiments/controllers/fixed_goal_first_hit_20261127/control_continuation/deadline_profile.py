"""Score command effects over time on the same exact native starts at every deadline."""
import json
from itertools import product
from pathlib import Path

import numpy as np

from hpc_runs.first_hit_control.aggregate_evaluation import competing_first_records, contrast_summary
from hpc_runs.first_hit_control.field_cue_lookup import digest, read_events
from witnessed_choices import DEADLINES, HISTORIES, IDENTITIES, arrival_times

HERE = Path(__file__).resolve().parent


def observed_prefix(row, deadline):
    """Keep a terminal ambiguity only when its unavailable observation could precede the deadline."""
    if not row["issued"]:
        return row
    elapsed = row["elapsed"]
    time = row.get("hit_time")
    if time is not None and not 0 <= time <= elapsed:
        raise ValueError("Hit time outside recorded command")
    return dict(issued=True, elapsed=min(deadline, elapsed),
                hit_time=time if time is not None and time <= deadline else None,
                censored=row["censored"] and elapsed <= deadline)


def archive_index(events, policy):
    # The compact historical table has no terminal times. arrival_times rejects every
    # unissued or terminal-unknown event, so early stopping is identified by the own hit.
    times = arrival_times(events, policy)
    index = {}
    for s, r, c in product(IDENTITIES, HISTORIES, IDENTITIES):
        stop = times[s, r, c, c]
        elapsed = int(stop) if np.isfinite(stop) else max(DEADLINES)
        for g, t in enumerate(times[s, r, c]):
            index[policy, s, r, c, g] = dict(issued=True, elapsed=elapsed, censored=False,
                                            hit_time=int(t) if np.isfinite(t) else None)
    return index


def switch_counts(pairs):
    n = len(pairs)
    return dict(pairs=n, favorable=sum(p["lower"] == 1 for p in pairs),
                adverse=sum(p["upper"] == -1 for p in pairs),
                unchanged=sum(p["lower"] == p["upper"] == 0 for p in pairs),
                unresolved=sum(p["lower"] != p["upper"] for p in pairs),
                lower=sum(p["lower"] for p in pairs)/n if n else None,
                upper=sum(p["upper"] for p in pairs)/n if n else None)


def profile(index, policy, sources, goals, repeats, deadlines=DEADLINES):
    """Use with a checked historical index or the output of native metrics_v2.packets."""
    output = {}
    for h in deadlines:
        truncated = {key: observed_prefix(row, h) for key, row in index.items() if key[0] == policy}
        pairs = competing_first_records(truncated, policy, sources, goals, repeats, h)
        summary = contrast_summary(pairs, sources)
        interval = summary["source_cluster_bootstrap"]["identification_endpoint_envelope"]
        output[h] = dict(switch_counts(pairs), source_cluster_95=interval,
                         by_goal={g: switch_counts([p for p in pairs if p["goal"] == g]) for g in goals})
    return output


def historical():
    runtime = HERE.parent / "runtime"
    inputs, policies = {}, {}
    shared_events = None
    for cohort in ("original", "stationary"):
        folder = runtime / f"full_{cohort}_results"
        event_path = folder / "fields/first_events.csv.gz"
        aggregate_path = folder / "aggregate/aggregate.json"
        inputs[cohort] = dict(events=digest(event_path), aggregate=digest(aggregate_path))
        events = read_events(event_path)
        reference = json.loads(aggregate_path.read_text())["competing_target_FIRST"]
        baseline = {k: row for k,row in events.items() if k[0] == "source"}
        if shared_events is not None and baseline != shared_events:
            raise ValueError("Frozen PPO event tables differ")
        shared_events = baseline
        for policy in ("source", "first_hit"):
            name = "ppo" if policy == "source" else cohort
            if name not in policies:
                curves = profile(archive_index(events, policy), policy, IDENTITIES, IDENTITIES, len(HISTORIES))
                policies[name] = curves
            last = policies[name][max(DEADLINES)]
            for measured, certified in [(last, reference[policy]["overall"])] + [
                (last["by_goal"][g], reference[policy]["per_goal"][str(g)]) for g in IDENTITIES
            ]:
                if (measured["pairs"] != certified["declared_comparisons"] or
                    measured["lower"] != certified["mean_lower_bound"] or
                    measured["upper"] != certified["mean_upper_bound"]):
                    raise ValueError("Final horizon differs from certified native FIRST")
    return dict(schema="intrmotiv/native-fixed-panel-deadlines/v1", inputs=inputs,
                analysis_sha256=digest(Path(__file__)), histories=48, noninitial_commands_per_policy=720,
                policies=policies)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = historical()
    with args.output.open("x") as dest:
        json.dump(result, dest, indent=2, allow_nan=False)
        dest.write("\n")

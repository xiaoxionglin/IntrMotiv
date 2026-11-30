"""Evaluate stationary commands where other native controllers witness a choice."""
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np

from hpc_runs.first_hit_control.field_cue_lookup import digest, read_events


HERE = Path(__file__).resolve().parent
IDENTITIES = range(16)
HISTORIES = range(3)
DEADLINES = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def arrival_times(events, policy):
    """Positive times are decision indices. Infinity means no observed hit on this path."""
    shape = (len(IDENTITIES), len(HISTORIES), len(IDENTITIES), len(IDENTITIES))
    times = np.full(shape, np.inf)
    for source, repeat, command, goal in product(IDENTITIES, HISTORIES, IDENTITIES, IDENTITIES):
        key = (source, repeat, command, goal)
        row = events[(policy,) + key]
        if row["issued"] != "True":
            raise ValueError(f"Missing native path {key}")
        outcome = row["outcome"]
        if outcome in ("hit", "initial"):
            t = int(row["observed_time"])
            if (source == goal) != (t == 0) or not 0 <= t <= max(DEADLINES):
                raise ValueError(f"Unexpected hit time for {key}")
            times[key] = t
        elif outcome not in ("absent_by_deadline", "absent_before_command_stop"):
            raise ValueError(f"Unresolved native outcome {key}: {outcome}")
        if command == goal and outcome == "absent_before_command_stop":
            raise ValueError(f"Path stopped early without its own winner at {key}")
    return times


def one_decision(witnesses, stationary):
    examples = []
    strata = Counter()
    for source, repeat in product(IDENTITIES, HISTORIES):
        for goal in set(IDENTITIES) - {source}:
            other_commands = sorted(set(IDENTITIES) - {source, goal})
            witnessed_hit = witnesses[:, source, repeat, other_commands, goal] == 1
            if not witnessed_hit.any():
                strata["no_witness_hit"] += 1
            elif witnessed_hit.all():
                strata["all_witnesses_hit"] += 1
            else:
                strata["both_hit_and_miss_witnessed"] += 1
                examples.append(dict(source=source, repeat=repeat, goal=goal,
                    witness_hits=int(witnessed_hit.sum()),
                    own_hit=int(stationary[source, repeat, goal, goal] == 1),
                    alternate_hits=int((stationary[source, repeat, other_commands, goal] == 1).sum())))
    own = sum(e["own_hit"] for e in examples)
    alternate = sum(e["alternate_hits"] for e in examples)
    n = len(examples)
    return dict(all_noninitial_requests=sum(strata.values()), strata=dict(strata),
                selectable_requests=n, histories=len({(e["source"], e["repeat"]) for e in examples}),
                goals=sorted({e["goal"] for e in examples}),
                own_hits=own, own_trials=n, alternate_hits=alternate, alternate_trials=n * 14,
                mean_command_effect=own/n - alternate/(n*14),
                no_stationary_command_hit=sum(e["own_hit"]+e["alternate_hits"] == 0 for e in examples),
                per_selectable_request=examples)


def pair_order(witnesses, stationary, deadline):
    """Both orders must be positively witnessed on third-command paths in two other policies."""
    counts = Counter()
    starts = set()
    goals = set()
    for source, repeat in product(IDENTITIES, HISTORIES):
        candidates = set(IDENTITIES) - {source}
        for left, right in combinations(sorted(candidates), 2):
            third = sorted(candidates - {left, right})
            left_times = witnesses[:, source, repeat, third, left]
            right_times = witnesses[:, source, repeat, third, right]
            if not ((left_times < right_times) & (left_times <= deadline)).any():
                continue
            if not ((right_times < left_times) & (right_times <= deadline)).any():
                continue
            starts.add((source, repeat))
            goals.update((left, right))
            for goal, rival in ((left, right), (right, left)):
                counts["directed_comparisons"] += 1
                for command, arm in ((goal, "own_first"), (rival, "alternate_first")):
                    when = stationary[source, repeat, command, goal]
                    other = stationary[source, repeat, command, rival]
                    counts[arm] += int(when <= deadline and when < other)
    n = counts["directed_comparisons"]
    return dict(deadline=deadline, histories=len(starts), goals=len(goals), **counts,
                mean_command_effect=(counts["own_first"]-counts["alternate_first"])/n if n else None)


def main():
    runtime = HERE.parent / "runtime"
    paths = {run: runtime / f"full_{run}_results/fields/first_events.csv.gz"
             for run in ("original", "stationary")}
    original = read_events(paths["original"])
    stationary = read_events(paths["stationary"])
    if any(len(events) != 2*16*3*16*16 for events in (original, stationary)):
        raise ValueError("Expected the complete two-policy cohorts")
    if any(row != stationary[key] for key, row in original.items() if key[0] == "source"):
        raise ValueError("Archived baseline rows differ between cohorts")
    witnesses = np.stack([arrival_times(original, name) for name in ("source", "first_hit")])
    acting = arrival_times(stationary, "first_hit")
    result = dict(native_input_sha256={run: digest(path) for run, path in paths.items()},
                  one_decision=one_decision(witnesses, acting),
                  all_unordered_pairs=16*3*105,
                  pair_order_by_deadline=[pair_order(witnesses, acting, h) for h in DEADLINES])
    (HERE / "witnessed_choices.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()

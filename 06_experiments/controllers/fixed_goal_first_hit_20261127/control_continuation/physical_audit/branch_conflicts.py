"""Check whether two grounded starts with one DG identity require different next actions."""
from collections import Counter
from itertools import combinations

ACTIONS = range(5)
GOALS = range(16)


def classify(left, right, goal):
    """Rows map each observed primitive to its verified next winner; omitted actions remain unknown."""
    left_hit = {a for a, winner in left.items() if winner == goal}
    right_hit = {a for a, winner in right.items() if winner == goal}
    left_miss = set(left) - left_hit
    right_miss = set(right) - right_hit
    both_witnessed = bool(left_hit and right_hit)
    if left_hit & right_hit:
        verdict = "common_hit_observed"
    elif len(left_miss) == len(ACTIONS) or len(right_miss) == len(ACTIONS):
        verdict = "one_step_impossible_at_some_start"
    elif both_witnessed and (left_miss | right_miss) == set(ACTIONS):
        verdict = "different_actions_required"
    else:
        verdict = "unresolved"
    # A reversal among two tested actions can coexist with a third action that works at both starts.
    reversed_choices = bool((left_hit & right_miss) and (right_hit & left_miss))
    return verdict, both_witnessed, reversed_choices


def summarize(starts):
    if set(starts) != {(s,r) for s in GOALS for r in range(3)}:
        raise ValueError("Expected three verified start histories for every DG identity")
    all_rows = []
    for s in GOALS:
        for l, r in combinations(range(3), 2):
            left, right = starts[s,l], starts[s,r]
            distinct_fields = (left["field_status"] == right["field_status"] == "mapped_component"
                               and left["component"] != right["component"])
            for g in GOALS:
                if g == s:
                    continue
                verdict, both, reverse = classify(left["action_winners"], right["action_winners"], g)
                all_rows.append(dict(source=s, repeats=[l,r], target=g, verdict=verdict,
                                     both_have_observed_hit=both, reversed_choices=reverse,
                                     different_mapped_components=distinct_fields))
    def tally(rows):
        counts = Counter(r["verdict"] for r in rows)
        return dict(cases=len(rows), common_hit_observed=counts["common_hit_observed"],
                    different_actions_required=counts["different_actions_required"],
                    one_step_impossible_at_some_start=counts["one_step_impossible_at_some_start"],
                    unresolved=counts["unresolved"], both_have_observed_hit=sum(r["both_have_observed_hit"] for r in rows),
                    reversed_choices=sum(r["reversed_choices"] for r in rows))
    return dict(all_cases=tally(all_rows), by_target={g:tally([r for r in all_rows if r["target"] == g]) for g in GOALS},
                distinct_mapped_components=tally([r for r in all_rows if r["different_mapped_components"]]),
                both_one_step_hits=[r for r in all_rows if r["both_have_observed_hit"]],
                start_occupancy=dict(Counter(row["field_status"] for row in starts.values())),
                starts_by_witnessed_actions=dict(Counter(len(row["action_winners"]) for row in starts.values())))


def verify_branches(paths, events):
    import numpy as np

    branches = {}
    policies = {"ppo": ("original","source"), "finite": ("original","first_hit"),
                "stationary": ("stationary","first_hit")}
    for row in paths:
        source, repeat, command = (row[k] for k in ("source","repeat","command"))
        cohort, policy = policies[row["policy"]]
        table = events[cohort]
        initial = table[policy,source,repeat,command,source]
        position = [float(initial[k]) for k in ("x","y","heading")]
        posed = row["poses"][0]
        if position != [posed[0], posed[1], posed[4]] or initial["outcome"] != "initial":
            raise ValueError("Initial pose differs between independently scored archives")
        fields = dict(source=source, repeat=repeat, seed=row["seed"],
                      previous_action=row["prefix"][-1] if row["prefix"] else None,
                      position_yaw=position, field_status=initial["field_status"],
                      component=int(initial["component"]) if initial["component"] else None,
                      initial_dg=row["dg"][0].tolist())
        key = (source,repeat)
        start = branches.setdefault(key, dict(**fields, action_winners={}, action_poses={}, action_trials=Counter()))
        if any(start[k] != v for k,v in fields.items()):
            raise ValueError("Commands with this start label do not share the same starting conditions")
        if command == source:
            if row["actions"]:
                raise ValueError("Initially satisfied command took an action")
            continue
        if not row["actions"] or len(row["dg"]) < 2:
            raise ValueError("Historical first-step observation missing")
        vector = row["dg"][1]
        winner = int(np.argmax(vector)) if np.max(vector) > 0 else None
        other_hits = [g for g in GOALS if g != source and table[policy,source,repeat,command,g]["observed_time"] == "1"]
        if other_hits != ([winner] if winner not in (source,None) else []):
            raise ValueError("Independent first-event table disagrees with native winner")
        a = row["actions"][0]
        if a not in ACTIONS:
            raise ValueError("Unexpected native action")
        observed = row["poses"][1]
        if start["action_winners"].setdefault(a,winner) != winner or start["action_poses"].setdefault(a,observed) != observed:
            raise ValueError("Equal first actions produced different observed outcomes at a matched native start")
        start["action_trials"][a] += 1
    if any(sum(s["action_trials"].values()) != 45 for s in branches.values()):
        raise ValueError("Expected 15 noninitial commands from each of three archived policies per start")
    return branches


def analyze(archive):
    import csv
    from pathlib import Path
    import sys
    import torch
    from hpc_runs.first_hit_control.field_cue_lookup import read_events, digest

    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent))
    from historical_prefix.archive import load_archive

    sealed, paths, _ = load_archive(archive)
    runtime = here.parents[1]/"runtime"
    tables = {c:runtime/f"full_{c}_results/fields/first_events.csv.gz" for c in ("original","stationary")}
    starts = verify_branches(paths, {c:read_events(p) for c,p in tables.items()})
    scores = summarize(starts)
    choices_path = here.parent/"historical_prefix/first_actions.csv"
    with choices_path.open() as f:
        choices = {(int(r["source"]),int(r["repeat"]),int(r["goal"])):r for r in csv.DictReader(f)}
    for row in scores["both_one_step_hits"]:
        s, g = row["source"], row["target"]
        left, right = row["repeats"]
        a, b = (sealed[s,rep]["signature"] for rep in (left,right))
        row["identical_pixels"] = torch.equal(a["obs"],b["obs"])
        row["identical_pre_observation_state"] = torch.equal(a["__state"],b["__state"])
        row["table_choices"] = [{k:int(choices[s,rep,g][k]) for k in ("state","context","immediate","planned")}
                                for rep in (left,right)]
    return dict(schema="intrmotiv/historical-first-action-conflicts/v1", archive_sha256=digest(archive),
                field_event_sha256={c:digest(p) for c,p in tables.items()}, source_sha256=digest(Path(__file__)),
                candidate_choices_sha256=digest(choices_path), starts=[starts[k] for k in sorted(starts)], **scores)


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = analyze(args.archive)
    with args.output.open("x") as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+"\n")

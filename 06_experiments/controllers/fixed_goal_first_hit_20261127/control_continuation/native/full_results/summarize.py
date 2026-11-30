"""Align the certified table and student scores on exactly the same native cohorts."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

POLICIES = ("one_step", "planned", "distilled", "blind")
GOALS = range(16)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def paired_groups(table, student):
    if (table["phase"] != "full" or table["cohort"] != student["cohort"] or not table["qualified"]
            or table["starts_receipt_sha256"] != student["bindings"]["starts_receipt"]):
        raise ValueError("Official scores belong to different or incomplete cohorts")
    mapping = {"all_histories": "all"}
    if table["cohort"] == "fresh":
        if table["pilot_seeds"] != student["pilot_seeds"]:
            raise ValueError("Disagreement about screened discovery seeds")
        mapping.update(pilot="pilot", remaining_histories="nonpilot", pilot_seed_disjoint="seed_disjoint")
    for name, actor_name in mapping.items():
        reference = table[name]
        actor = student["goal_control"][actor_name]
        if (reference["histories"] != actor["histories"] or not actor["complete_blind_zero_first"]
                or not all(reference["blind"].values())):
            raise ValueError(f"Matched starts or blind trajectories differ in {name}")
        # Student-side optional controls can be unavailable when its scorer runs earlier.
        # Those actually scored must reproduce the independently sealed table analysis.
        for policy in set(actor["policies"]) & set(reference["policies"]):
            for field in ("arrivals", "requests", "issued", "by_goal", "first", "first_bounds"):
                if actor["policies"][policy][field] != reference["policies"][policy][field]:
                    raise ValueError(f"Independent {policy} scores disagree on {field}")
        groups = dict(reference["policies"], distilled=actor["policies"]["distilled"])
        yield actor_name, reference, actor, groups


def numeric_row(cohort, group, policy, target, metrics, table_reach, student_reach, exact_time=None):
    first = metrics["first"]
    requests, timed = metrics["requests"], metrics["n_time_known"]
    # Conservative limits for rows excluded from the table scorer's observed-time mean.
    known_sum = (metrics["mean_time_known_restricted"] or 0) * timed
    time_bounds = [known_sum / requests, (known_sum + 256 * (requests - timed)) / requests] if requests else [None,None]
    if exact_time is not None and requests:
        exact_lower, exact_upper = exact_time["mean_restricted_time_bounds"]
        if exact_lower < time_bounds[0]-1e-8 or exact_upper > time_bounds[1]+1e-8:
            raise ValueError("Restricted-time bounds disagree between scorers")
        time_bounds = [exact_lower, exact_upper]
    interval = metrics["discovery_seed_bootstrap"]
    seed_count = interval["seeds_with_comparisons"] if interval else 0
    ci = interval["identification_endpoint_envelope"] if seed_count >= 2 else None
    return dict(cohort=cohort, histories=group, policy=policy, target=target, eligible=requests,
                issued=metrics["issued"], confirmed_hits=metrics["arrivals"], timed=timed,
                time_lower=time_bounds[0], time_upper=time_bounds[1],
                table_panel_other_command=table_reach["other_command"],
                table_panel_own_only=table_reach["own_command_only"], table_panel_unknown=table_reach["unknown"],
                student_panel_other_command=student_reach["other_command"],
                student_panel_own_only=student_reach["own_command_only"], student_panel_unknown=student_reach["unknown"],
                compared=first["declared_comparisons"], identified=first["identified_comparisons"],
                first_lower=first["mean_lower_bound"],first_upper=first["mean_upper_bound"],
                discovery_seeds=seed_count, seed95_lower=ci[0] if ci else None, seed95_upper=ci[1] if ci else None)


def summarize(table_path, student_path):
    table, student = read(table_path), read(student_path)
    cohort = table["cohort"]
    output = []
    for group, reference, actor, policies in paired_groups(table, student):
        for policy in POLICIES:
            metrics = policies[policy]
            if metrics["requests"] != 15 * len(reference["histories"]):
                raise ValueError("Incomplete eligible denominator")
            for target in ("all", *map(str, GOALS)):
                values = metrics if target == "all" else metrics["by_goal"][target]
                # The archived student scorer includes only controls available when it ran.
                # Its counts and those from the complete table panel can overlap.
                table_reach, student_reach = [
                    panel["reachability"] if target == "all" else panel["reachability_by_goal"][target]
                    for panel in (reference, actor)
                ]
                if any(sum(reach.values()) != values["requests"] for reach in (table_reach, student_reach)):
                    raise ValueError("Reachability categories did not cover every allowed request")
                time = None
                if policy == "distilled":
                    time = actor["student_time"] if target == "all" else actor["student_time_by_goal"][target]
                output.append(numeric_row(cohort, group, policy, target, values, table_reach, student_reach, time))
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("student", type=Path)
    p.add_argument("csv", type=Path)
    args = p.parse_args()
    rows = summarize(args.table, args.student)
    with args.csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(table=digest(args.table), student=digest(args.student), csv=digest(args.csv), rows=len(rows))))

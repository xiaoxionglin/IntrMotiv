"""Publish full per-goal numeric tables from the two certified recovered cohorts."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
RUNTIME = STUDY / "runtime"
LAUNCH = RUNTIME / "recovered_successors_v2/rendered"
sys.path.insert(0, str(RUNTIME / "recovered_full_analysis"))
from complete_local import GOALS, LOOKUP, RESULTS, cue, publish, read, verified_cohort
from hpc_runs.first_hit_control.aggregate_evaluation import file_hash

LABELS = {"original": "finite_horizon", "stationary": "stationary"}
CROSS_ROOT = HERE.parent / "physical_crossings/full"
STORED = STUDY / "fields_reuse/stored_graph.csv"
STORED_CSV_SHA = "8553273499ceb417f3bcd1741459a86af29ac950190bba400f4ddd9d98fc1f72"


def csv_rows(path):
    with (
        gzip.open(path, "rt", newline="")
        if path.suffix == ".gz"
        else path.open(newline="")
    ) as f:
        yield from csv.DictReader(f)


def emit(directory, name, rows):
    with (directory / name).open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def cohort_inputs(cohort, physical):
    native = verified_cohort(cohort, LAUNCH)
    root = RESULTS[cohort]
    receipt = read(root / "retrieval.json")
    names = (
        "aggregate/aggregate.json",
        "aggregate/source_target.csv",
        "command_metrics.json",
        "traces/summary.json",
        "fields/first_events.csv.gz",
        "fields/summary.json",
    )
    inputs = {root / name: receipt["outputs"][name]["sha256"] for name in names}
    inputs[root / "retrieval.json"] = file_hash(root / "retrieval.json")
    traces = read(root / "traces/summary.json")
    inputs[root / "traces/spatial_graphs.npz"] = traces["outputs"]["spatial_graphs.npz"]
    inputs[root / "recovered_source_summary.json"] = file_hash(
        root / "recovered_source_summary.json"
    )
    if physical:
        folder = CROSS_ROOT / (
            "main_r1" if cohort == "original" else "stationary_projected_r1"
        )
        cross = read(folder / "summary.json")
        inputs[folder / "summary.json"] = file_hash(folder / "summary.json")
        inputs.update({folder / k: v for k, v in cross["output_sha256"].items()})
        if (
            cross["scope"] != native["panel"]
            or cross["included_sources"] != GOALS
            or inputs[root / "aggregate/aggregate.json"]
            not in cross["input_sha256"].values()
            or native["field_sha256"] not in cross["input_sha256"].values()
        ):
            raise ValueError("Physical/aggregate provenance mismatch")
    for path, digest in inputs.items():
        if file_hash(path) != digest:
            raise ValueError(f"Changed certified input {path}")
    ag = read(root / "aggregate/aggregate.json")
    metrics = read(root / "command_metrics.json")
    if (
        metrics["aggregate_sha256"] != inputs[root / "aggregate/aggregate.json"]
        or native["field_sha256"] not in traces["input_hashes"].values()
        or inputs[root / "aggregate/aggregate.json"]
        not in traces["input_hashes"].values()
    ):
        raise ValueError("Time/geometry summaries do not bind these inputs")
    matrix = {p: [] for p in ("source", "first_hit")}
    for r in csv_rows(root / "aggregate/source_target.csv"):
        for p in matrix:
            matrix[p].append(
                {
                    k.removeprefix(p + "_"): v
                    for k, v in r.items()
                    if k.startswith(p + "_")
                }
                | {
                    k: r[k]
                    for k in (
                        "source",
                        "goal",
                        "declared_histories",
                        "initially_satisfied",
                    )
                }
            )
    with np.load(root / "traces/spatial_graphs.npz", allow_pickle=False) as n:
        edges = {p: n[p + "_observed_winner_transitions"].copy() for p in matrix}
    events = cue.read_events(root / "fields/first_events.csv.gz")
    if (
        traces["silent_index"] != 16
        or any(len(m) != 256 for m in matrix.values())
        or any(x.shape != (17, 17) for x in edges.values())
        or len(events) != 2 * 16 * 3 * 16 * 16
    ):
        raise ValueError("Incomplete source-target or trajectory panel")
    return dict(
        agg=ag,
        metrics=metrics,
        edges=edges,
        traces=traces,
        matrix=matrix,
        events=events,
        physical=cross if physical else None,
        entry_file=folder / "path_goal_entries.csv.gz" if physical else None,
        inputs=inputs,
    )


def first_fields(summary):
    ci = summary["source_cluster_bootstrap"]["identification_endpoint_envelope"] or (
        None,
        None,
    )
    return dict(
        first_pairs=summary["declared_comparisons"],
        first_identified_pairs=summary["identified_comparisons"],
        first_mean=summary["point_estimate_if_fully_identified"],
        first_lower=summary["mean_lower_bound"],
        first_upper=summary["mean_upper_bound"],
        first_source_bootstrap95_low=ci[0],
        first_source_bootstrap95_high=ci[1],
    )


def winner_rows(data, policy, label):
    ag = data["agg"]
    time = data["metrics"]["per_goal"]
    events = defaultdict(list)
    for (p, s, _, c, g), row in data["events"].items():
        if p == policy and c == g and s != g and row["outcome"] == "hit":
            events[g].append(row)
    rows = []
    for scope in [*GOALS, "all"]:
        overall = scope == "all"
        counts = (
            ag["outcomes"][policy]
            if overall
            else ag["outcomes"][policy]["per_goal"][str(scope)]
        )
        first = ag["competing_target_FIRST"][policy]
        first = first["overall"] if overall else first["per_goal"][str(scope)]
        goals = GOALS if overall else [scope]
        hits = [r for g in goals for r in events[g]]
        n = counts["declared_nontrivial_own_rows"]
        if (
            len(hits) != counts["successful_nontrivial_own_rows"]
            or n != len(goals) * 45
            or first["declared_comparisons"] != len(goals) * 630
        ):
            raise ValueError("Complete one-donor noninitial denominator mismatch")
        t = median(int(r["observed_time"]) for r in hits) if hits else None
        if (
            not overall
            and t
            != time[str(scope)]["confirmed_arrival_times"][policy]["median_decisions"]
        ):
            raise ValueError(
                "Confirmed hit times disagree with certified command_metrics"
            )
        restrictions = [
            time[str(g)]["mean_restricted_arrival_time"][policy] for g in goals
        ]
        means = [
            sum(x[endpoint] * x["declared_comparisons"] for x in restrictions) / n
            for endpoint in ("mean_lower_bound", "mean_upper_bound")
        ]
        rows.append(
            dict(
                policy=label,
                goal=scope,
                declared=n,
                issued=counts["issued_nontrivial_own_rows"],
                missing=counts["missing_nontrivial_own_rows"],
                censored=counts["censored_nontrivial_own_rows"],
                initial_winner=counts["initially_satisfied_own_rows"],
                winner_hits=len(hits),
                winner_rate_lower=counts["success_lower_bound_declared"],
                winner_rate_upper=counts["success_upper_bound_declared"],
                confirmed_median_decisions=t,
                restricted_time_mean_lower=means[0],
                restricted_time_mean_upper=means[1],
                **first_fields(first),
            )
        )
    return rows


def physical_rows(data, policy, label):
    summary = data["physical"]["policies"][policy]
    available = defaultdict(set)
    for field in read(LOOKUP)["assignments"]:
        available[field["goal"]].add((field["goal"], field["component"]))
    entries = defaultdict(Counter)
    comps = defaultdict(set)
    for row in csv_rows(data["entry_file"]):
        if (
            row["policy"] != policy
            or row["source"] == row["command"]
            or row["command"] != row["goal"]
        ):
            continue
        g = int(row["goal"])
        if (
            row["issued"] == "True"
            and row["winner_time_for_command"]
            and not row["first_observed_time"]
        ):
            status = (
                "winner_without_field_all_poses_surveyed"
                if not row["first_unknown_pose"] and row["unknown_terminal"] == "False"
                else "winner_without_field_unknown_poses"
            )
            entries[g][status] += 1
        comps[g].update(
            (g, int(c)) for c in json.loads(row["component_first_times"]).keys()
        )
    event_positions = defaultdict(Counter)
    for (p, s, _, c, g), e in data["events"].items():
        if p == policy and s != g and c == g and e["outcome"] == "hit":
            event_positions[g][e["field_status"]] += 1
    rows = []
    for g in [*GOALS, "all"]:
        overall = g == "all"
        own = (
            summary["all_nontrivial_own"]
            if overall
            else summary["per_goal"][str(g)]["own"]
        )
        paired = summary["paired"] if overall else summary["per_goal"][str(g)]["paired"]
        counts = Counter(own["counts"])
        goals = GOALS if overall else [g]
        visited = set.union(*(comps[x] for x in goals))
        declared = set.union(*(available[x] for x in goals))
        if not visited <= declared:
            raise ValueError("Observed component outside its certified atlas")
        extra = sum((entries[x] for x in goals), Counter())
        event = sum((event_positions[x] for x in goals), Counter())
        if (
            counts["winner_without_observed_field"] != sum(extra.values())
            or counts["winner_arrivals"] != sum(event.values())
            or paired["first"]["atlas_uncertainty"]["declared_comparisons"]
            != len(goals) * 630
        ):
            raise ValueError("Physical visit or winner-location cross-check failed")
        f = first_fields(paired["first"]["atlas_uncertainty"])
        observed = counts["observed_field_entry"]
        possible = observed + counts["no_entry_with_unknown"] + counts["unissued"]
        row = dict(
            policy=label,
            goal=g,
            declared=counts["declared"],
            issued=counts["issued"],
            winner_hits=counts["winner_arrivals"],
            observed_field_visit=observed,
            field_visit_rate_lower=observed / counts["declared"],
            field_visit_rate_upper=possible / counts["declared"],
            initial_inside=counts["initial_inside"],
            initial_unknown=counts["initial_unknown"],
            components_visited=len(visited),
            components_in_atlas=len(declared),
            visited_component_ids=(
                None if overall else json.dumps(sorted(c for _, c in visited))
            ),
            multiple_components_visited_trials=counts["multiple_components_visited"],
            first_visit_before_winner=counts["field_before_winner"],
            first_visit_at_winner=counts["field_at_winner"],
            observed_field_without_winner=counts["field_without_winner"],
            winner_without_observed_field=counts["winner_without_observed_field"],
            winner_without_field_all_poses_surveyed=extra[
                "winner_without_field_all_poses_surveyed"
            ],
            winner_without_field_unknown_poses=extra[
                "winner_without_field_unknown_poses"
            ],
            no_field_visit_with_unknown=counts["no_entry_with_unknown"],
            unknown_before_first_visit=counts["unknown_before_observed_entry"],
            first_visit_median_decisions=own["observed_entry_time"]["median"],
            first_visit_mean_decisions=own["observed_entry_time"]["mean"],
            first_positive_visit_median_decisions=own["positive_entry_time"]["median"],
            winner_pose_in_component=event["mapped_component"],
            winner_pose_outside_half_peak=event["outside_half_peak"],
            winner_pose_unmapped=event["unmapped_bin"],
            winner_pose_out_of_bounds=event["out_of_bounds"],
            pose_samples=counts["observed_pose_samples"],
            unmapped_samples=counts["in_bounds_unmapped_samples"],
            out_of_bounds_samples=counts["out_of_bounds_samples"],
            unknown_terminal=counts["unknown_terminal"],
            median_atlas_samples_at_first_visit=own[
                "occupancy_at_first_observed_entry"
            ]["median"],
            common_prefix_mean_decisions=paired["common_cutoff"]["mean"],
            unequal_stops=paired["unequal_stops"],
            identical_xy_prefixes=paired["identical_xy_prefixes"],
            own_simultaneous_field_entries=paired["own_order"].get("tie", 0),
            competitor_simultaneous_field_entries=paired["competitor_order"].get(
                "tie", 0
            ),
            sampled_physical_pairs=paired["first"]["sampled_observed_difference"]["n"],
            sampled_physical_first=paired["first"]["sampled_observed_difference"][
                "mean"
            ],
            sampled_target_entry_contrast=paired["target_entry"][
                "sampled_observed_difference"
            ]["mean"],
            **{f"physical_{k}": v for k, v in f.items()},
        )
        rows.append(row)
    return rows


def paired_changes(policies):
    rows = []
    for data, policy, label in policies:
        if policy == "source":
            continue
        for g in GOALS:
            time = data["metrics"]["per_goal"][str(g)]
            measures = {
                "arrival_probability": data["agg"]["paired_candidate_minus_source"][
                    "per_goal"
                ][str(g)],
                "FIRST": time["candidate_minus_source_FIRST"],
                "restricted_time_decisions": time[
                    "candidate_minus_source_restricted_time"
                ],
            }
            for measure, source in measures.items():
                ci = source["source_cluster_bootstrap"][
                    "identification_endpoint_envelope"
                ] or (None, None)
                rows.append(
                    dict(
                        candidate=label,
                        reference="frozen_PPO",
                        goal=g,
                        measure=measure,
                        comparisons=source["declared_comparisons"],
                        identified=source["identified_comparisons"],
                        mean=source["point_estimate_if_fully_identified"],
                        lower=source["mean_lower_bound"],
                        upper=source["mean_upper_bound"],
                        source_bootstrap95_low=ci[0],
                        source_bootstrap95_high=ci[1],
                    )
                )
    return rows


def graph_rows(policies):
    stored = list(csv_rows(STORED))
    reliable = np.zeros((16, 16), bool)
    for r in stored:
        reliable[int(r["source"]), int(r["target"])] = (
            r["canonical_reliable_edge"] == "True"
        )
    reach = reliable.copy()
    for k in GOALS:
        reach |= reach[:, k, None] & reach[None, k, :]
    if len(stored) != 256 or reliable.sum() != 15 or reach.sum() != 16:
        raise ValueError("Stored graph summary differs")
    rows = []
    groups = []
    totals = []
    for data, p, label in policies:
        cells = {(int(r["source"]), int(r["goal"])): r for r in data["matrix"][p]}
        for r in stored:
            s, g = int(r["source"]), int(r["target"])
            directed = cells[s, g]
            state = (
                "diagonal"
                if s == g
                else "stored_direct"
                if reliable[s, g]
                else "stored_indirect"
                if reach[s, g]
                else "no_stored_path"
            )
            rows.append(
                dict(
                    policy=label,
                    source=s,
                    goal=g,
                    stored_class=state,
                    stored_attempt_mass=r["stored_attempt_mass"],
                    stored_success_mass=r["stored_success_mass"],
                    stored_smoothed_success_ratio=r["stored_smoothed_success_ratio"],
                    stored_success_elapsed_decisions=r[
                        "stored_success_elapsed_decisions"
                    ],
                    observed_adjacent_winner_transitions=int(data["edges"][p][s, g]),
                    declared=int(directed["declared_histories"]),
                    issued=int(directed["issued"]),
                    missing=int(directed["missing"]),
                    censored=int(directed["censored"]),
                    confirmed_requested=int(directed["confirmed_hits"]),
                    winner_rate_lower=directed["success_lower"],
                    winner_rate_upper=directed["success_upper"],
                )
            )
        e = data["edges"][p]
        if (
            int(e.sum())
            != data["traces"]["policies"][p]["observed_adjacent_winner_pairs"]
        ):
            raise ValueError("Executed graph totals mismatch")
        totals.append(
            dict(
                policy=label,
                observed_sample_pairs=int(e.sum()),
                winner_self_transitions=int(np.trace(e[:16, :16])),
                winner_to_other_winner=int(e[:16, :16].sum() - np.trace(e[:16, :16])),
                winner_to_silent=int(e[:16, 16].sum()),
                silent_to_winner=int(e[16, :16].sum()),
                silent_to_silent=int(e[16, 16]),
                visited_pose_bins=data["traces"]["policies"][p]["visited_bins"],
                possible_pose_bins=data["traces"]["policies"][p]["total_bins"],
            )
        )
        for state in (
            "stored_direct",
            "stored_indirect",
            "no_stored_path",
            "all_off_diagonal",
        ):
            sub = [
                r
                for r in rows
                if r["policy"] == label
                and r["source"] != r["goal"]
                and (state == "all_off_diagonal" or r["stored_class"] == state)
            ]
            groups.append(
                dict(
                    policy=label,
                    stored_class=state,
                    ordered_pairs=len(sub),
                    observed_adjacent_pair_types=sum(
                        r["observed_adjacent_winner_transitions"] > 0 for r in sub
                    ),
                    observed_adjacent_transitions=sum(
                        r["observed_adjacent_winner_transitions"] for r in sub
                    ),
                    pairs_with_any_confirmed_arrival=sum(
                        r["confirmed_requested"] > 0 for r in sub
                    ),
                    pairs_with_three_confirmed_arrivals=sum(
                        r["confirmed_requested"] == 3 for r in sub
                    ),
                    total_commands=sum(r["declared"] for r in sub),
                    issued=sum(r["issued"] for r in sub),
                    censored=sum(r["censored"] for r in sub),
                    confirmed_requested=sum(r["confirmed_requested"] for r in sub),
                )
            )
    return rows, groups, totals


def compare_baseline(a, b):
    native_a, native_b = a["agg"], b["agg"]
    if (
        native_a["identities"]["source_checkpoint_sha256"]
        != native_b["identities"]["source_checkpoint_sha256"]
    ):
        raise ValueError("Rendered cohorts use different frozen donors")
    # Reused cohort receipts explicitly point to the same immutable source evaluations.
    if [
        x.get("imported_control", {}).get("trials_sha256")
        for x in native_b["input_receipts"]
    ] != [x["trials_sha256"] for x in native_a["input_receipts"]]:
        raise ValueError("Imported fresh-source raw-trial identities differ")
    policy = "source"
    for series in ("outcomes", "competing_target_FIRST"):
        if native_a[series][policy] != native_b[series][policy]:
            raise ValueError(f"Frozen baseline {series} mismatch")
    if (
        a["matrix"][policy] != b["matrix"][policy]
        or not np.array_equal(a["edges"][policy], b["edges"][policy])
        or a["physical"]["policies"][policy] != b["physical"]["policies"][policy]
        or a["traces"]["policies"][policy] != b["traces"]["policies"][policy]
    ):
        raise ValueError("Frozen baseline graphs, fields, commands or traces differ")
    for k in GOALS:
        for series in ("confirmed_arrival_times", "mean_restricted_arrival_time"):
            if (
                a["metrics"]["per_goal"][str(k)][series][policy]
                != b["metrics"]["per_goal"][str(k)][series][policy]
            ):
                raise ValueError("Frozen baseline timing mismatch")
    for key, e in a["events"].items():
        if key[0] == policy and b["events"][key] != e:
            raise ValueError("Frozen baseline first-event traces differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", choices=LABELS)
    args = parser.parse_args()
    if args.preview:
        data = cohort_inputs(args.preview, False)
        for p, label in (("source", "frozen_PPO"), ("first_hit", LABELS[args.preview])):
            print(json.dumps(winner_rows(data, p, label)[-1]))
        return
    a, b = (cohort_inputs(k, True) for k in LABELS)
    compare_baseline(a, b)
    policies = [
        (a, "source", "frozen_PPO"),
        (a, "first_hit", "finite_horizon"),
        (b, "first_hit", "stationary"),
    ]
    graph_protocol = STORED.with_name("protocol.json")
    graph_summary = STORED.with_name("summary.json")
    graph_audit = RUNTIME / "field_reuse_audit.json"
    audit = read(graph_audit)
    if (
        file_hash(STORED) != STORED_CSV_SHA
        or read(graph_summary)["protocol_sha256"] != file_hash(graph_protocol)
        or file_hash(graph_audit) not in read(graph_protocol)["inputs"].values()
        or audit["artifacts"]["checkpoint"]["sha256"]
        != a["agg"]["identities"]["source_checkpoint_sha256"]
    ):
        raise ValueError("Frozen stored graph/donor provenance differs")

    def render(work):
        winners = [r for d, p, label in policies for r in winner_rows(d, p, label)]
        physical = [r for d, p, label in policies for r in physical_rows(d, p, label)]
        graph, groups, totals = graph_rows(policies)
        emit(work, "winner_control.csv", winners)
        emit(work, "physical_fields.csv", physical)
        emit(work, "paired_changes.csv", paired_changes(policies))
        emit(work, "graph_pairs.csv", graph)
        emit(work, "graph_summary.csv", groups)
        emit(work, "trace_totals.csv", totals)

    files = {
        **a["inputs"],
        **b["inputs"],
        STORED: STORED_CSV_SHA,
        **{
            p: file_hash(p)
            for p in (
                Path(__file__),
                LOOKUP,
                graph_protocol,
                graph_summary,
                graph_audit,
            )
        },
    }
    inputs = {str(k.relative_to(STUDY)): v for k, v in files.items()}
    print(publish(HERE / "tables", inputs, render))


if __name__ == "__main__":
    main()

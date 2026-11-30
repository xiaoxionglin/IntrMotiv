"""Test source-conditioned option selection on held-out, matched trajectories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .field_cue_lookup import digest, read_events
from .option_dispatch import (
    FOLDER, GOALS, STUDY, Library, collected_seeds, grid_library, load_partial,
    native_library, score, store,
)
from .option_repertoire import fit_table, fitting_bounds


def held_out_scores(library, fold_labels):
    if len(fold_labels) != len(library.starts) or len(set(fold_labels)) < 2:
        raise ValueError("Each history needs a fold, with independent calibration histories")
    bounds = fitting_bounds(library)
    direct = list(range(library.times.shape[-1]))
    fixed = {i: direct for i in range(len(fold_labels))}
    shared, conditional = {}, {}
    folds = []
    for fold in sorted(set(fold_labels)):
        train = [i for i, label in enumerate(fold_labels) if label != fold]
        test = [i for i, label in enumerate(fold_labels) if label == fold]
        common_options, _ = fit_table(library, train, bounds[2], preserve_hits=True)
        by_source = defaultdict(list)
        for i in train:
            by_source[library.starts[i][0]].append(i)
        source_tables = {}
        test_sources = sorted({library.starts[i][0] for i in test})
        for source in test_sources:
            source_tables[source], _ = fit_table(library, by_source[source], bounds[2], preserve_hits=True)
        for i in test:
            shared[i] = common_options
            conditional[i] = source_tables[library.starts[i][0]]
        folds.append({
            "held_out_fold": fold,
            "test_histories": [library.starts[i] for i in test],
            "training_starts_per_test_source": {s: len(by_source[s]) for s in test_sources},
            "goal_only_options": common_options,
            "source_conditioned_options": source_tables,
        })
    return {"folds": folds, **{name: score(library, tables, bounds) for name, tables in
                               (("direct", fixed), ("goal_only", shared), ("source_and_goal", conditional))}}


def grid_panel(shifted):
    starts, seed_groups, times, outcomes, fields, files = [], [], [], [], [], {}
    for seed in (8, 99, 123):
        folder = STUDY / f"projected_grid_r1/seed_{seed}/projected"
        library = grid_library(folder)
        files[str(seed)] = digest(folder / "trials.csv")
        for i, (source, _) in enumerate(library.starts):
            choices = np.arange(GOALS)
            if shifted:
                choices = (choices + 1 + source % 2) % GOALS
            starts.append((source, seed))
            seed_groups.append(seed)
            times.append(library.times[i, choices])
            outcomes.append(library.outcomes[i, choices])
            fields.append(library.fields[i, choices])
    library = Library(starts, np.stack(times), np.stack(outcomes), np.stack(fields), library.horizon)
    return {"trajectory_hashes": files, **held_out_scores(library, seed_groups)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["grid", "partial", "reserved"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--union-summary", type=Path)
    parser.add_argument("--retrieval", type=Path)
    args = parser.parse_args()
    result = {"schema": "intrmotiv/source-conditioned-option-selection/v1", "phase": args.phase,
              "design_sha256": digest(FOLDER / "source_conditioned_design.md"),
              "source_sha256": {name: digest(Path(__file__).with_name(name)) for name in
                                ("source_conditioned_option.py", "option_repertoire.py", "option_dispatch.py")}}
    if args.phase == "grid":
        for name, shift in (("correct_vocabulary", False), ("source_shifted_vocabulary", True)):
            result[name] = grid_panel(shift)
    elif args.phase == "partial":
        events, report, receipt = load_partial("stationary_projected_r1")
        library = native_library(events, "first_hit", report["included_sources"])
        result["events_sha256"] = receipt["sha256"]
        result["included_sources"] = report["included_sources"]
        result["control"] = held_out_scores(library, collected_seeds(library, report))
    else:
        receipt = json.loads(args.retrieval.read_text())
        union = json.loads(args.union_summary.read_text())
        result["events_sha256"] = digest(args.events)
        result["union_summary_sha256"] = digest(args.union_summary)
        result["retrieval_sha256"] = digest(args.retrieval)
        if (receipt["cohort"] != "stationary" or
                receipt["outputs"]["fields/first_events.csv.gz"]["sha256"] != result["events_sha256"] or
                result["union_summary_sha256"] not in receipt["input_summaries"].values()):
            raise ValueError("Reserved event data or matched starts differ from the verified native cohort")
        sources = list(range(12, 16))
        library = native_library(read_events(args.events), "first_hit", sources)
        seeds = {(r["source"], r["repeat"]): r["seed"] for r in union["matched_start_signatures"]}
        if set(seeds) != set(library.starts):
            raise ValueError("Incomplete reserved matched-start signatures")
        result["included_sources"] = sources
        result["control"] = held_out_scores(library, [seeds[s] for s in library.starts])
    store(args.output, result)


if __name__ == "__main__":
    main()

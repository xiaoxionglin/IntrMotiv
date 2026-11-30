"""Count positive reachability witnesses from the exact matched start of each request."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY.parents[2]))
from hpc_runs.first_hit_control.field_cue_lookup import digest, read_events


def count_witnesses(paths, goals, histories):
    result = []
    for goal in goals:
        counts = Counter()
        for source, repeat in histories:
            if source == goal:
                counts["initial"] += 1
                continue
            counts["declared_noninitial"] += 1
            observed = set()
            unresolved = False
            for policy, events in paths.items():
                for command in goals:
                    outcome = events[(source, repeat, command, goal)]["outcome"]
                    if outcome == "hit":
                        observed.add((policy, command))
                    elif outcome in ("unissued", "terminal_unknown"):
                        unresolved = True
                    elif outcome not in ("absent_by_deadline", "absent_before_command_stop"):
                        raise ValueError(f"Unexpected noninitial DG outcome {outcome}")
            other = any(command != goal for _, command in observed)
            counts["any_witness"] += bool(observed)
            counts["other_command_witness"] += other
            counts["only_own_command_witness"] += bool(observed) and not other
            counts["unwitnessed_on_all_recorded_paths"] += not observed
            counts["unwitnessed_with_incomplete_trace"] += not observed and unresolved
            for policy in paths:
                hit = (policy, goal) in observed
                counts[policy + "_own_hits"] += hit
                counts[policy + "_own_hits_with_other_witness"] += hit and other
                counts[policy + "_own_misses_with_a_witness"] += bool(observed) and not hit and (
                    paths[policy][source, repeat, goal, goal]["outcome"] not in ("unissued", "terminal_unknown"))
        result.append({"goal": goal, **counts})
    return result


def main():
    paths, hashes = {}, {}
    for cohort in ("original", "stationary"):
        directory = STUDY / "runtime" / f"full_{cohort}_results"
        event_path = directory / "fields/first_events.csv.gz"
        receipt = json.loads((directory / "retrieval.json").read_text())
        hashes[cohort] = digest(event_path)
        if receipt["cohort"] != cohort or receipt["outputs"]["fields/first_events.csv.gz"]["sha256"] != hashes[cohort]:
            raise ValueError("Unbound complete event table")
        events = read_events(event_path)
        if len(events) != 2 * 16 * 3 * 16 * 16:
            raise ValueError("Incomplete native event panel")
        baseline = {k[1:]: v for k, v in events.items() if k[0] == "source"}
        if "ppo" in paths and paths["ppo"] != baseline:
            raise ValueError("Two baseline copies must contain identical matched paths")
        paths["ppo"] = baseline
        fitted = "finite" if cohort == "original" else "stationary"
        paths[fitted] = {k[1:]: v for k, v in events.items() if k[0] == "first_hit"}
    rows = count_witnesses(paths, range(16), [(s, r) for s in range(16) for r in range(3)])
    totals = {name: sum(r[name] for r in rows) for name in rows[0] if name != "goal"}
    if (totals["declared_noninitial"] != 720 or totals["initial"] != 48 or
            totals["any_witness"] + totals["unwitnessed_on_all_recorded_paths"] != 720 or
            totals["other_command_witness"] + totals["only_own_command_witness"] != totals["any_witness"]):
        raise AssertionError("Reachability categories must exhaust the declared panel")
    output = HERE / "reachability"
    with TemporaryDirectory(dir=HERE) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        with (stage / "per_goal.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        doc = dict(schema="intrmotiv/empirical-exact-start-reachability/v1", input_event_hashes=hashes,
                   source_sha256=digest(__file__), table_sha256=digest(stage / "per_goal.csv"), totals=totals,
                   scope="Positive witness within the observed 256-decision route from that exact start; an "
                         "unwitnessed request has unknown physical reachability. Other-command witnesses exclude "
                         "all paths commanded to the target itself across all three controllers.")
        (stage / "summary.json").write_text(json.dumps(doc, indent=2) + "\n")
        stage.rename(output)


if __name__ == "__main__":
    main()

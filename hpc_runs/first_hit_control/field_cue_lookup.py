"""Evaluate atlas-assisted field commands through previously executed DG options."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_lookup(archive):
    if digest(archive) != "a7848b1e8ed0cd526bd87c90d41f348af4008c7f1a8074a51801756df2dc3eb7":
        raise ValueError("Expected the frozen common-panel archive")
    with np.load(archive) as data:
        labels = data["post_inhibition_field_component_labels"][1]
        if data["post_inhibition_field_threshold_fractions"][1] != .5:
            raise ValueError("Expected half-peak labels")
        mass = data["post_inhibition_rate_maps"] * data["post_inhibition_occupancy"][:, :, None]
    totals = mass.sum(axis=(0, 1))
    if (totals <= 0).any():
        raise ValueError("A routing option has zero recorded mass")
    mapping = []
    for goal in range(labels.shape[-1]):
        field = labels[:, :, goal]
        for component in np.unique(field[field > 0]):
            fractions = mass[field == component].sum(axis=0) / totals
            route = int(fractions.argmax())
            mapping.append(dict(goal=goal, component=int(component), route=route,
                                fractions=fractions.tolist()))
    return dict(field_sha256=digest(archive), assignments=mapping)


def read_events(path):
    opener = gzip.open if path.suffix == ".gz" else open
    events = {}
    with opener(path, "rt") as stream:
        for row in csv.DictReader(stream):
            key = (row["policy"], *(int(row[k]) for k in ("source", "repeat", "command", "goal")))
            if key in events:
                raise ValueError(f"Duplicate path/goal event {key}")
            events[key] = row
    return events


def outcome(event, component):
    if event["outcome"] in ("unissued", "terminal_unknown"):
        return "unknown"
    if event["outcome"] == "hit":
        if event["field_status"] in ("unmapped_bin", "out_of_bounds"):
            return "unknown"
        if event["field_status"] == "mapped_component":
            return "hit" if int(event["component"]) == component else "different_component"
        if event["field_status"] == "outside_half_peak":
            return "outside_half_peak"
    if event["outcome"] in ("absent_by_deadline", "absent_before_command_stop"):
        return event["outcome"]
    raise ValueError(f"Unexpected noninitial event {event}")


def evaluate(lookup, events, sources):
    goals = range(16)
    policies = ("source", "first_hit")
    expected = len(policies)*len(sources)*3*16*16
    if len(events) != expected:
        raise ValueError(f"Expected {expected} path/goal observations")
    results = []
    for policy in policies:
        for goal in goals:
            fields = [f for f in lookup["assignments"] if f["goal"] == goal]
            if not fields:
                raise ValueError("Missing component vocabulary")
            for mode in ("identity", "atlas"):
                outcomes, times = defaultdict(Counter), defaultdict(list)
                upper_extra = 0
                for source in sources:
                    if source == goal:
                        continue
                    for repeat in range(3):
                        unknown_routes = set()
                        for field in fields:
                            comp = field["component"]
                            route = field["route"] if mode == "atlas" else goal
                            e = events[policy, source, repeat, route, goal]
                            label = outcome(e, comp)
                            outcomes[comp][label] += 1
                            if label == "unknown":
                                unknown_routes.add(route)
                            if label == "hit":
                                times[comp].append(int(e["observed_time"]))
                        # Same path can first encounter at most one requested component.
                        upper_extra += len(unknown_routes)
                hits = sum(c["hit"] for c in outcomes.values())
                issued_or_missing = sum(sum(c.values()) for c in outcomes.values())
                results.append(dict(policy=policy, goal=goal, mode=mode, components=len(fields),
                    declared=issued_or_missing, successes=hits, rate_lower=hits/issued_or_missing,
                    rate_upper=(hits+upper_extra)/issued_or_missing,
                    per_component={c:dict(counts=dict(n), median_success_time=median(times[c]) if times[c] else None)
                                   for c,n in outcomes.items()}))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("npz", type=Path)
    score = commands.add_parser("score")
    score.add_argument("lookup", type=Path)
    score.add_argument("events", type=Path)
    score.add_argument("--sources", type=int, nargs="+", required=True)
    for sub in (score, build):
        sub.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "build":
        report = build_lookup(args.npz)
    else:
        if len(set(args.sources)) != len(args.sources) or not set(args.sources) <= set(range(16)):
            parser.error("Expected a disjoint source subset from the native vocabulary")
        report = dict(lookup_sha256=digest(args.lookup), events_sha256=digest(args.events),
                      sources=args.sources, unidentified_sources=sorted(set(range(16))-set(args.sources)),
                      results=evaluate(json.loads(args.lookup.read_text()), read_events(args.events), args.sources))
    report["implementation_sha256"] = digest(__file__)
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

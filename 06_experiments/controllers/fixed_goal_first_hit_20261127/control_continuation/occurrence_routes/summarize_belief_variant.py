"""Summarize an authenticated 16-DG, four-reset physical arrival panel."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def tally(paths):
    eligible = [path for path in paths if path["outcome"] != "already_inside"]
    first = [path for path in eligible if path["outcome"] == "intended_first"]
    outcomes = Counter(path["outcome"] for path in eligible)
    target_eligible = [path for path in paths if path["times"][path["choice"]] != 0]
    return dict(eligible=len(eligible), intended_first=outcomes["intended_first"],
                rival_first=outcomes["rival_first"], neither=outcomes["neither"],
                eventual_target=sum(path["target_arrived"] for path in eligible),
                target_eligible=len(target_eligible),
                eventual_from_outside_target=sum(path["target_arrived"] for path in target_eligible),
                changed_paths=sum(path["changed_actions"] > 0 for path in eligible),
                graph_target_entries=sum(path["entry_action"] == "graph" for path in first))


def command_contrast(pairs):
    """Compare each physical region under its own versus the other command."""
    counts = Counter()
    for pair in pairs:
        assert [path["choice"] for path in pair] == [0, 1]
        assert (pair[0]["outcome"] == "already_inside") == (pair[1]["outcome"] == "already_inside")
        if pair[0]["outcome"] == "already_inside":
            continue
        unique = 0
        for region, own in enumerate(pair):
            alternative = pair[1 - region]
            own_time = own["times"][region]
            other_time = alternative["times"][region]
            own_arrival, other_arrival = own_time is not None, other_time is not None
            counts["destination_pairs"] += 1
            counts["own_arrival"] += own_arrival
            counts["swapped_arrival"] += other_arrival
            counts["arrival_gain"] += own_arrival and not other_arrival
            counts["arrival_loss"] += other_arrival and not own_arrival
            counts["own_first"] += own["outcome"] == "intended_first"
            counts["swapped_first"] += alternative["outcome"] == "rival_first"
            if own_arrival and other_arrival:
                counts["arrived_under_both"] += 1
                counts["earlier_when_requested"] += own_time < other_time
                counts["later_when_requested"] += own_time > other_time
            unique += own_arrival and not other_arrival
        counts["matched_starts"] += 1
        counts["both_exclusive_to_own_command"] += unique == 2
    names = ("matched_starts", "destination_pairs", "own_arrival", "swapped_arrival",
             "arrival_gain", "arrival_loss", "own_first", "swapped_first", "arrived_under_both",
             "earlier_when_requested", "later_when_requested", "both_exclusive_to_own_command")
    return {name: counts[name] for name in names}


def summarize(raw, candidate=None):
    packets = json.loads(raw)["packets"]
    expected = {(g, s) for g in range(16) for s in range(847000, 847004)}
    assert len(packets) == len(expected) and all(packet["baseline_parity"] for packet in packets)
    assert {(p["binding"][3], p["binding"][4]) for p in packets} == expected
    modes = list(dict.fromkeys(row["mode"] for row in packets[0]["rows"]))
    data = {}
    for packet in packets:
        goal, seed = packet["binding"][3:5]
        assert [(r["mode"], r["choice"]) for r in packet["rows"]] == [
            (mode, choice) for mode in modes for choice in (0, 1)
        ]
        for row in packet["rows"]:
            data.setdefault((goal, seed, row["choice"]), {})[row["mode"]] = row
    assert all(len({r["outcome"] == "already_inside" for r in pair.values()}) == 1
               for pair in data.values())

    def counts(keys):
        return {mode: tally([data[key][mode] for key in keys]) for mode in modes}

    paired = {}
    candidate = candidate or modes[1]
    if candidate not in modes[1:]:
        raise ValueError(f"Unknown candidate: {candidate}")
    for reference in (mode for mode in modes if mode != candidate):
        events = Counter()
        for pair in data.values():
            trial, control = pair[candidate], pair[reference]
            if trial["outcome"] == "already_inside":
                continue
            for name, a, b in (
                ("intended_first", trial["outcome"] == "intended_first", control["outcome"] == "intended_first"),
                ("eventual_target", trial["target_arrived"], control["target_arrived"]),
            ):
                events[f"{name}_gained"] += a and not b
                events[f"{name}_lost"] += b and not a
        paired[reference] = dict(events)
    coverage = {}
    for mode in modes:
        successful = {(g, s, c) for (g, s, c), rows in data.items() if rows[mode]["outcome"] == "intended_first"}
        coverage[mode] = dict(occurrences=len({(g, c) for g, _, c in successful}),
                              paired_success=sum((g, s, 0) in successful and (g, s, 1) in successful
                                                 for g, s in expected))
    def contrast(keys):
        return {mode: command_contrast([[data[g, s, c][mode] for c in (0, 1)] for g, s in keys])
                for mode in modes}

    switch = dict(pooled=contrast(sorted(expected)),
                  by_seed={s: contrast([(g, s) for g in range(16)]) for s in range(847000, 847004)},
                  by_goal={g: contrast([(g, s) for s in range(847000, 847004)]) for g in range(16)})
    return dict(output_sha256=hashlib.sha256(raw).hexdigest(), packets=len(packets), pooled=counts(data),
                release_packet_counts=dict(Counter(p["binding"][0] for p in packets)),
                by_seed={s: counts([key for key in data if key[1] == s]) for s in range(847000, 847004)},
                by_goal={g: counts([key for key in data if key[0] == g]) for g in range(16)},
                coverage=coverage, paired=paired, command_switch=switch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("--candidate")
    parser.add_argument("--contrast-only", action="store_true")
    args = parser.parse_args()
    summary = summarize(args.aggregate.read_bytes(), args.candidate)
    if args.contrast_only:
        summary = {k: summary[k] for k in ("output_sha256", "packets", "command_switch")}
    print(json.dumps(summary, indent=2))

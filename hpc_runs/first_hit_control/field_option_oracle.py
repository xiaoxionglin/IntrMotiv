"""Post hoc selection ceiling on recorded, independently executed, stopped options."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from .field_cue_lookup import digest, outcome, read_events


def classify_options(events, components):
    """A given option's first observed target event can certify at most one component."""
    counts = Counter({component: 0 for component in components})
    unresolved = Counter()
    for event in events:
        # The frozen scoring rule treats terminal/unissued and unmappable hits as unknown.
        result = outcome(event, components[0])
        if result in ("hit", "different_component"):
            comp = int(event["component"])
            if comp not in counts:
                raise ValueError("Observed component outside frozen lookup")
            counts[comp] += 1
        elif result == "unknown":
            reason = event["field_status"] if event["outcome"] == "hit" else event["outcome"]
            unresolved[reason] += 1
    known = sum(n > 0 for n in counts.values())
    # Every unresolved option can add at most ONE as-yet-unreached component.
    upper = min(len(components), known + sum(unresolved.values()))
    return counts, unresolved, known, upper


def evaluate(lookup_path, events_path, sources, output):
    lookup = json.loads(lookup_path.read_text())
    events = read_events(events_path)
    if len(set(sources)) != len(sources) or not sources or not set(sources) <= set(range(16)):
        raise ValueError("Invalid source panel")
    if len(events) != 2 * len(sources) * 3 * 16**2:
        raise ValueError("Expected complete source/history/command/goal panel from both policies")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    per_goal, overall = [], {}
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "oracle"
        work.mkdir()
        with (work / "start_component.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["policy","source","repeat","goal","component","known_matching_options",
                "unmapped_options","out_of_bounds_options","terminal_unknown_options","unissued_options",
                "individually_feasible_lower","individually_feasible_upper"])
            for policy in ("source", "first_hit"):
                pooled = Counter()
                goal_lower, goal_upper = [], []
                for goal in range(16):
                    comps = [item["component"] for item in lookup["assignments"] if item["goal"] == goal]
                    if not comps or len(set(comps)) != len(comps):
                        raise ValueError("Missing or duplicate component IDs")
                    totals, multiplicity, unknown = Counter(), Counter(), Counter()
                    for source in sources:
                        if source == goal:
                            continue
                        for rep in range(3):
                            rows = [events[policy, source, rep, opt, goal] for opt in range(16)]
                            matches, unresolved, lower, upper = classify_options(rows, comps)
                            n_unknown = sum(unresolved.values())
                            for c,n in sorted(matches.items()):
                                writer.writerow([policy, source, rep, goal, c, n,
                                    unresolved["unmapped_bin"], unresolved["out_of_bounds"],
                                    unresolved["terminal_unknown"], unresolved["unissued"],
                                    int(bool(n)), int(bool(n or n_unknown))])
                            totals.update(dict(histories=1, intentions=len(comps),
                                               feasible_lower=lower, feasible_upper=upper))
                            multiplicity.update(matches.values())
                            unknown.update(unresolved)
                    if totals['intentions']:
                        lo = totals['feasible_lower']/totals['intentions']
                        hi = totals['feasible_upper']/totals['intentions']
                        goal_lower.append(lo)
                        goal_upper.append(hi)
                    else:
                        lo, hi = None, None
                    per_goal.append(dict(policy=policy, goal=goal, components=len(comps),
                        **dict(totals), rate_lower=lo, rate_upper=hi,
                        unresolved_option_events_by_reason=dict(unknown),
                        intentions_by_number_of_matching_options=dict(sorted(multiplicity.items()))))
                    pooled.update(totals)
                overall[policy]=dict(**dict(pooled), micro_lower=pooled['feasible_lower']/pooled['intentions'],
                    micro_upper=pooled['feasible_upper']/pooled['intentions'], macro_lower=mean(goal_lower),
                    macro_upper=mean(goal_upper), macro_goals=len(goal_lower))
        result = dict(schema="intrmotiv/recorded-option-field-oracle/v1",
            analysis="post hoc diagnostic", included_sources=sources, excluded_sources=sorted(set(range(16))-set(sources)),
            lookup_sha256=digest(lookup_path), input_events_sha256=digest(events_path),
            implementation_sha256=digest(__file__), start_component_csv_sha256=digest(work/"start_component.csv"),
            semantics="Noninitial source-goal pairs only. Each component intention may choose any of the 16 recorded own-command-stopped paths after seeing its outcome. Unknown options can collectively cover at most one additional component per option at a given start and goal. Upper bounds allow different unknown options to cover different components and can be loose. Macro weights each assessed target equally. Per-goal rates weight its histories and components equally. This ceiling applies only to these saved paths.",
            per_goal=per_goal, overall=overall)
        (work/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        work.rename(output)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lookup",type=Path)
    parser.add_argument("events",type=Path)
    parser.add_argument("--sources",type=int,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(evaluate(args.lookup,args.events,args.sources,args.output)["overall"]))

"""Score sealed native packets, certify blind trajectories and isolate held-out seeds."""
import argparse
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
from statistics import mean

from metrics import GOALS, POLICIES, competing_first_records, contrast_summary, digest, read


PILOT = {(0, 0), (8, 0)}
DROP = {"trajectory", "executed_actions", "prefix_actions", "initial_scores"}


def compare_prefix(longest, current):
    shared = min(len(longest), len(current))
    return (current if len(current) > len(longest) else longest), longest[:shared] == current[:shared]


def blind_prefixes(rows):
    action_ref, observation_ref = [], []
    action_ok = observation_ok = True
    for row in rows:
        actions, trace = row["executed_actions"], row["trajectory"]
        # A physical terminal takes an action but does not yield a certified final observation.
        if len(actions) != row["elapsed"] or len(trace) != len(actions) + 1 - int(row["successor_unknown"]):
            raise ValueError("Incomplete blind trace")
        observed = []
        for i, state in enumerate(trace):
            if state["elapsed"] != i:
                raise ValueError("Blind trace has a decision-time gap")
            # The outgoing action is censored at the end of a shorter trajectory.
            observed.append(tuple(state[k] for k in ("position", "rotation", "dg", "winner")))
        action_ref, same_actions = compare_prefix(action_ref, actions)
        observation_ref, same_observations = compare_prefix(observation_ref, observed)
        action_ok &= same_actions
        observation_ok &= same_observations
    return dict(issued_commands=len(rows), same_actions=action_ok, same_pose_and_dg=observation_ok)


def packets(root, cohort, histories, goals=GOALS, policies=POLICIES):
    signature, table = digest(root / "starts/receipt.json"), digest(root / "policy.npz")
    index, seeds, blind = {}, {}, {}
    for source, rep in histories:
        blind_rows = []
        for policy, command in product(policies, goals):
            location = root / "packets" / cohort / f"s{source}_r{rep}" / policy / str(command)
            receipt = read(location / "receipt.json")
            trace_path = location / "trials.jsonl"
            if (receipt["binding"] != [signature, table, cohort, source, rep, policy, command] or
                    digest(trace_path) != receipt["files"]["trials.jsonl"]):
                raise ValueError("Invalid native packet binding")
            rows = [json.loads(line) for line in trace_path.read_text().splitlines()]
            if len(rows) != len(goals) or {r["target"] for r in rows} != set(goals):
                raise ValueError("Incomplete command packet")
            for row in rows:
                target = row["target"]
                key = (policy, source, rep, command, target)
                if (tuple(row[k] for k in ("policy", "source", "repeat", "command", "target")) != key or
                        row["cohort"] != cohort or row["commanded"] != (command == target) or
                        row["initially_at_target"] != (source == target) or
                        row["initially_at_command"] != (source == command)):
                    raise ValueError("Unexpected native trial or starting identity")
                if row["issued"]:
                    if not row["exact_start_verified"] or row["prefix_seed"] != seeds.setdefault(
                            (source, rep), row["prefix_seed"]):
                        raise ValueError("Matched start failed seed or state check")
                    if policy == "blind" and row["commanded"]:
                        blind_rows.append(row)
                index[key] = {k:v for k,v in row.items() if k not in DROP}
        blind[source, rep] = blind_prefixes(blind_rows)
    return index, seeds, blind


def independent_histories(histories, seeds):
    """Keep undiscovered histories explicit; they cannot establish seed independence."""
    pilot_seeds = {seeds[h] for h in PILOT if h in seeds}
    remaining = sorted(set(histories) - PILOT)
    distinct = [h for h in remaining if h in seeds and seeds[h] not in pilot_seeds]
    return remaining, distinct, sorted(pilot_seeds)


def classify_routes(index, histories, goals, policies):
    reach, order = {}, {}
    for s, r in histories:
        options = list(product(policies, (g for g in goals if g != s)))
        for g in set(goals) - {s}:
            witnessed = {c for p,c in options if index[p,s,r,c,g]["issued"] and index[p,s,r,c,g]["hit"]}
            reach[s,r,g] = ("other_command" if witnessed - {g} else "own_command_only" if witnessed else "unknown")
        for g,c in combinations(sorted(set(goals) - {s}), 2):
            first = set()
            for p, cmd in options:
                if cmd in (g,c):
                    continue
                left, right = (index[p,s,r,cmd,target] for target in (g,c))
                if not left["issued"] or not right["issued"]:
                    continue
                a, b = left.get("hit_time"), right.get("hit_time")
                if a is not None and b is not None and a == b:
                    raise ValueError("Distinct DG winners appeared simultaneously")
                if a is not None and (b is None or a < b):
                    first.add(g)
                if b is not None and (a is None or b < a):
                    first.add(c)
            order[s,r,g,c] = ("neither", "one", "both")[len(first)]
    return reach, order


def cohort_report(histories, index, blind, records, reach, order, goals=GOALS, policies=POLICIES, seeds=None):
    selected = set(histories)
    sources = sorted({s for s,_ in selected})
    def counts(rows, keys):
        tally = Counter(rows)
        return {k:tally[k] for k in keys}
    reach_labels = ("other_command", "own_command_only", "unknown")
    reaches = {(s,r,g):label for (s,r,g),label in reach.items() if (s,r) in selected}
    witnessed_order = {(s,r,g,c):label for (s,r,g,c),label in order.items() if (s,r) in selected}
    output = dict(histories=sorted(selected),
                  reachability=counts(reaches.values(), reach_labels),
                  reachability_by_goal={g:counts((v for key,v in reaches.items() if key[-1] == g), reach_labels)
                                        for g in goals},
                  third_command_unordered_pairs=counts(witnessed_order.values(), ("neither","one","both")),
                  policies={})
    if not selected:
        return output
    complete_seeds = seeds is not None and all(h in seeds for h in selected)
    known_seeds = sorted({seeds[h] for h in selected if h in (seeds or {})})
    output.update(known_discovery_seeds=known_seeds, complete_seed_assignment=complete_seeds)
    for policy in policies:
        comparisons = [a for a in records[policy] if (a["source"],a["repeat"]) in selected]
        own = [index[policy,s,r,g,g] for s,r in histories for g in goals if g != s]
        def group(rows, outcomes):
            known_time = [a["hit_time"] if a["hit"] else 256 for a in outcomes if a["issued"] and not a["censored"]]
            summary = contrast_summary(rows, sources)
            seed_bootstrap = None
            if complete_seeds:
                # Sources sampled in the same discovery episode need not be independent.
                by_seed = [dict(a, source=seeds[a["source"],a["repeat"]]) for a in rows]
                boot = contrast_summary(by_seed, known_seeds)["source_cluster_bootstrap"]
                seed_bootstrap = dict(unit="discovery seed", sampled_seeds=len(known_seeds),
                                      seeds_with_comparisons=boot["clusters_with_comparisons"],
                                      interval_level=boot["interval_level"],
                                      identification_endpoint_envelope=boot["identification_endpoint_envelope"])
            return dict(requests=len(outcomes), issued=sum(a["issued"] for a in outcomes),
                        arrivals=sum(a["issued"] and a["hit"] for a in outcomes),
                        mean_time_known_restricted=mean(known_time) if known_time else None, n_time_known=len(known_time),
                        first_bounds=[summary["mean_lower_bound"], summary["mean_upper_bound"]], first=summary,
                        discovery_seed_bootstrap=seed_bootstrap)
        by_order = {}
        for stratum in ("neither","one","both"):
            eligible = [a for a in comparisons if witnessed_order[
                (a["source"], a["repeat"], *sorted((a["goal"],a["competitor"])))] == stratum]
            by_order[stratum] = contrast_summary(eligible, sources)
        output["policies"][policy] = dict(group(comparisons, own), by_goal={g:group(
            [a for a in comparisons if a["goal"] == g],[a for a in own if a["target"] == g]) for g in goals},
            by_witnessed_order=by_order)
    output["blind"] = dict(complete=all(blind[h]["issued_commands"] == len(goals) for h in histories),
                           same_actions=all(blind[h]["same_actions"] for h in histories),
                           same_pose_and_dg=all(blind[h]["same_pose_and_dg"] for h in histories))
    return output


def analyze(root, phase, cohort):
    if phase == "pilot" and cohort != "fresh":
        raise ValueError("Pilot is confined to fresh starts")
    repeats = 1 if phase == "pilot" else 3
    sources = [0,8] if phase == "pilot" else GOALS
    histories = list(product(sources, range(repeats)))
    index, seeds, blind = packets(root, cohort, histories)
    reach, order = classify_routes(index, histories, GOALS, POLICIES)
    records = {p:competing_first_records(index, p, sources, GOALS, repeats, 256) for p in POLICIES}
    def report(chosen):
        return cohort_report(chosen, index, blind, records, reach, order, seeds=seeds)
    full = report(histories)
    qualified = all(v["requests"] == v["issued"] for v in full["policies"].values())
    qualified &= all(full["blind"].values()) and full["policies"]["blind"]["first_bounds"] == [0.,0.]
    result = dict(schema="intrmotiv/native-action-table-analysis/v2", phase=phase, cohort=cohort,
                  implementation_sha256=digest(Path(__file__)), starts_receipt_sha256=digest(root/"starts/receipt.json"),
                  table_sha256=digest(root/"policy.npz"), all_histories=full, qualified=qualified,
                  expand=qualified and any(full["policies"][p]["first_bounds"][0] > 0 for p in ("one_step","planned")))
    if cohort == "fresh" and phase == "full":
        remaining, distinct, pilot_seeds = independent_histories(histories, seeds)
        result.update(pilot_seeds=pilot_seeds, pilot=report(sorted(PILOT)), remaining_histories=report(remaining),
                      pilot_seed_disjoint=report(distinct), undiscovered_remaining_histories=[h for h in remaining if h not in seeds],
                      overlapping_remaining_histories=[h for h in remaining if seeds.get(h) in pilot_seeds])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("pilot","full"))
    parser.add_argument("cohort", choices=("fresh","original"))
    args = parser.parse_args()
    print(json.dumps(analyze(args.root, args.phase, args.cohort), indent=2, allow_nan=False))

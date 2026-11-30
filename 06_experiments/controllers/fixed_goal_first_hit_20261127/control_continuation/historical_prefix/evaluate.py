"""Evaluate frozen C05 actions only on independently witnessed common-start prefixes."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from archive import ARCHIVE_SHA256, DEPTHS, HERE, coverage, load_archive
from hpc_runs.first_hit_control import randomized_action_probe
from hpc_runs.first_hit_control.support_analysis import file_hash

GOALS, SLOTS, WIDTH = 16, 71, 16 * 71
INJECT = 8


def advance(old, dg):
    """Replicate the donor's batchable float32 CA3 register update."""
    if old.dtype != np.float32 or dg.dtype != np.float32:
        raise ValueError("Donor state and DG must use native float32")
    updated = np.roll(old, 1, axis=-1)
    updated[..., 0] = 0
    updated[..., :INJECT] += dg[..., None]
    return updated


def validate_replay(path, report):
    if file_hash(path) != report["replay_sha256"]:
        raise ValueError("Unrecognized collector replay")
    with np.load(path, allow_pickle=False) as f:
        valid = np.flatnonzero(f["successor_core_valid"] & f["successor_valid"])
        old, next_core, dg = f["core"], f["successor_core"], f["successor_dg"]
    for batch in np.array_split(valid, max(1, len(valid) // 1000)):
        actual = next_core[batch, :WIDTH]
        computed = advance(old[batch, :WIDTH].reshape(-1, GOALS, SLOTS), dg[batch]).reshape(-1, WIDTH)
        if not np.array_equal(computed, actual):
            raise ValueError("Donor CA3 state failed exact parity")
        state = randomized_action_probe.state_codes(computed, GOALS, SLOTS)
        official = randomized_action_probe.state_codes(next_core[batch], GOALS, SLOTS)
        if not all(np.array_equal(a, b) for a, b in zip(state, official)):
            raise ValueError("Frozen table state changed")
    return dict(transitions=len(old), verified_successor_transitions=len(valid),
                matching_float32_elements=int(len(valid) * WIDTH), state_mismatches=0,
                detail_code_mismatches=0, sha256=report["replay_sha256"])


def path_states(start, dg):
    """Pass each archived observation through the register from the exact pre-encoding state."""
    state = start["signature"]["__state"].numpy().ravel()[:WIDTH].reshape(GOALS, SLOTS)
    states = np.empty((len(dg), GOALS, SLOTS), dtype=np.float32)
    for i, vector in enumerate(dg):
        state = advance(state, vector)
        states[i] = state
    return randomized_action_probe.state_codes(states.reshape(-1, WIDTH), GOALS, SLOTS)


def common_observations(paths):
    """Check repeated factual prefixes independently. Nodes never supply matches to evaluation."""
    seen = {}
    repeated = 0
    for row in paths:
        node = seen.setdefault((row["source"], row["repeat"]), {})
        for time, dg in enumerate(row["dg"]):
            if time:
                node = node.setdefault(row["actions"][time-1], {})
            if "dg" in node:
                if not np.array_equal(node["dg"], dg):
                    raise ValueError("A shared action prefix produced different native DG vectors")
                repeated += 1
            else:
                node["dg"] = dg
    return repeated


def common_first_poses(paths):
    poses, repeated = {}, 0
    for path in paths:
        if len(path["poses"]) < 2:
            continue
        key = path["source"], path["repeat"], path["actions"][0]
        pose = path["poses"][1]
        if key in poses:
            if not np.array_equal(poses[key], pose):
                raise ValueError("Repeated native first action reached a different physical pose")
            repeated += 1
        else:
            poses[key] = pose
    return repeated


def match_one(actions, winner, chosen, goal, horizon):
    """Compare one unbroken trajectory, stopping at target, mismatch, or recorded path end."""
    mismatch = np.flatnonzero(np.asarray(actions, dtype=int) != chosen[:len(actions)])
    acted = int(mismatch[0]) if len(mismatch) else len(actions)
    observed = min(acted, len(winner) - 1)
    hits = np.flatnonzero(np.asarray(winner)[:observed + 1] == goal)
    if len(hits):
        time = int(hits[0])
        return (time, time, "hit", time)
    return (acted, observed, "timeout" if observed == horizon else "unknown", None)


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(starts, paths, table, immediate):
    groups = defaultdict(list)
    for path in paths:
        groups[path["source"], path["repeat"]].append(path)
    cases, first_actions = [], []
    for key, group in sorted(groups.items()):
        source, repeat = key
        witnesses = defaultdict(list)
        initial = set()
        for path in group:
            winner, states = path_states(starts[key], path["dg"])
            initial.add(int(states[0]))
            # Cross-check all 2,304 original own outcomes before using their observations.
            times = np.flatnonzero(winner == path["command"])
            if (int(times[0]) if len(times) else None) != path["hit_time"]:
                raise ValueError("Original own-command detector time differs from reconstructed winner")
            chosen = table[states]
            for goal in range(GOALS):
                if goal == source:
                    continue
                result = match_one(path["actions"], winner, chosen[:, goal], goal, path["horizon"])
                witnesses[goal].append((*result, path["policy"], path["command"]))
        if len(initial) != 1:
            raise ValueError("Reconstructed initial states disagree across matched paths")
        state, = initial
        for goal in range(GOALS):
            first_actions.append(dict(source=source, repeat=repeat, goal=goal, state=state,
                                      context=state % (GOALS + 1), immediate=int(immediate[state, goal]),
                                      planned=int(table[state, goal])))
            if goal == source:
                continue
            # All comparator paths were traced independently; prefer an observed outcome then the longest.
            options = sorted(witnesses[goal], key=lambda x: (x[4], x[5]))
            acted, observed, status, hit, policy, command = max(
                options, key=lambda x: (x[2] != "unknown", x[1], x[0]))
            hits = {x[3] for x in options if x[2] == "hit"}
            if len(hits) > 1 or (hits and any(x[2] == "timeout" for x in options)):
                raise ValueError("Inconsistent independent witnesses of the candidate path")
            cases.append(dict(source=source, repeat=repeat, goal=goal, matched_actions=acted,
                              observed_successors=observed, status=status, hit_time=hit,
                              witness_policy=policy if acted else "", witness_command=command if acted else ""))
    return cases, first_actions


def summarize(cases):
    def counts(rows):
        values = Counter(r["status"] for r in rows)
        return {name: values[name] for name in ("hit", "timeout", "unknown")}

    return dict(counts=counts(cases),
                by_goal={g: counts(r for r in cases if r["goal"] == g) for g in range(GOALS)},
                observed_decisions_reached={h: sum(r["observed_successors"] >= h for r in cases) for h in DEPTHS},
                outcome_known_by_deadline={h: sum(r["observed_successors"] >= h
                                                  or r["status"] == "hit" and r["hit_time"] <= h
                                                  for r in cases) for h in DEPTHS},
                matched_decisions_median=float(np.median([r["matched_actions"] for r in cases])),
                matched_decisions_max=max(r["matched_actions"] for r in cases))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    fit = HERE.parent / "randomized_native"
    meta = json.loads((fit / "report.json").read_text())
    if (file_hash(fit / "policy.npz") != meta["policy_sha256"]
            or file_hash(randomized_action_probe.__file__) != meta["source_sha256"]
            or meta["expanded"] != SLOTS or meta["layout"]["goals"] != GOALS):
        raise ValueError("Unrecognized table, state coding implementation or layout")
    parity = validate_replay(args.replay, meta)
    starts, paths, receipts = load_archive(args.archive)
    support = coverage(starts, paths)
    (out / "coverage.json").write_text(json.dumps(support, indent=2) + "\n")
    repeated = common_observations(paths)
    with np.load(fit / "policy.npz", allow_pickle=False) as policy:
        cases, first = score(starts, paths, policy["planned_action"], policy["one_step_action"])
    if len(cases) != 720 or len(first) != 768:
        raise ValueError("Lost a declared historical request")
    write_rows(out / "requests.csv", cases)
    write_rows(out / "first_actions.csv", first)
    result = dict(schema="intrmotiv/historical-planned-action-prefix/v1", extraction_sha256=ARCHIVE_SHA256,
                  policy_sha256=meta["policy_sha256"], replay_parity=parity, archived_paths=len(paths),
                  shards=len(receipts), starts=len(starts), initially_satisfied=len(starts),
                  noninitial_requests=len(cases), historical_physical_terminals=sum(p["physical_done"] for p in paths),
                  duplicate_factual_dg_vectors_checked=repeated, duplicate_first_successor_poses_checked=common_first_poses(paths),
                  **summarize(cases))
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

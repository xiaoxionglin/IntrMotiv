"""Score complete native action-table cohorts with the existing matched FIRST estimand."""
import argparse
import json
import statistics
import sys
from pathlib import Path

from worker import BASE, GOALS, POLICIES, digest, read

RELEASE = BASE / "full_analysis_recovery_release_20261130"
if RELEASE.is_dir():
    sys.path.insert(0, str(RELEASE))
from hpc_runs.first_hit_control.aggregate_evaluation import competing_first_records, contrast_summary


def summarize(root, phase, cohort):
    sources = [0, 8] if phase == "pilot" else GOALS
    repeats = 1 if phase == "pilot" else 3
    signature = digest(root / "starts/receipt.json")
    table = digest(root / "policy.npz")
    output = {}
    for policy in POLICIES:
        index = {}
        own = []
        blind_prefix_agrees = True
        for s in sources:
            for r in range(repeats):
                longest = []
                for c in GOALS:
                    path = root / "packets" / cohort / f"s{s}_r{r}" / policy / str(c)
                    receipt = read(path / "receipt.json")
                    if (receipt["binding"] != [signature, table, cohort, s, r, policy, c] or
                            receipt["files"]["trials.jsonl"] != digest(path / "trials.jsonl")):
                        raise ValueError("Packet digest or start/policy binding differs")
                    rows = [json.loads(line) for line in (path / "trials.jsonl").read_text().splitlines()]
                    if len(rows) != len(GOALS) or {x["target"] for x in rows} != set(GOALS):
                        raise ValueError("Incomplete native command")
                    for row in rows:
                        key = (row["policy"], row["source"], row["repeat"], row["command"], row["target"])
                        if key[:4] != (policy, s, r, c) or row["cohort"] != cohort:
                            raise ValueError("Native trial does not belong to declared command")
                        index[key] = {k: v for k, v in row.items() if k not in ("trajectory", "executed_actions", "prefix_actions")}
                        if row["commanded"] and c != s:
                            own.append(index[key])
                        if policy == "blind" and row["commanded"] and row["issued"]:
                            actions = row["executed_actions"]
                            length = min(len(longest), len(actions))
                            blind_prefix_agrees &= longest[:length] == actions[:length]
                            if len(actions) > len(longest):
                                longest = actions
        records = competing_first_records(index, policy, sources, GOALS, repeats, 256)
        def report(selected, available):
            low = statistics.mean(a["lower"] for a in selected)
            high = statistics.mean(a["upper"] for a in selected)
            hit = sum(a["issued"] and a["hit"] for a in available)
            times = [a["hit_time"] if a["hit"] else 256 for a in available if a["issued"] and not a["censored"]]
            return dict(requests=len(available), issued=sum(a["issued"] for a in available),
                        arrivals=hit, first_bounds=[low, high], mean_time_known_restricted=statistics.mean(times) if times else None,
                        n_time_known=len(times))
        output[policy] = dict(report(records, own), by_goal={g: report([a for a in records if a["goal"] == g],
            [a for a in own if a["target"] == g]) for g in GOALS}, first=contrast_summary(records, sources),
            blind_shared_action_prefix_agrees=blind_prefix_agrees if policy == "blind" else None)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("phase", choices=("pilot", "full"))
    p.add_argument("cohort", choices=("fresh", "original"))
    args = p.parse_args()
    result = summarize(args.root, args.phase, args.cohort)
    qualified = all(v["requests"] == v["issued"] for v in result.values())
    blind = result["blind"]
    qualified &= blind["first_bounds"] == [0., 0.] and blind["blind_shared_action_prefix_agrees"]
    print(json.dumps(dict(results=result, qualified=qualified,
                          expand=qualified and any(result[k]["first_bounds"][0] > 0 for k in ("one_step", "planned"))),
                     indent=2, allow_nan=False))

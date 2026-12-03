"""Audit vision-only control against the matched privileged graph paths."""
import argparse
import json
from pathlib import Path

from score_branch_control import summarize_command
from score_route_order import digest, read_packet


def run(root, goal, seed):
    panel = root / "physical_panel.json"
    commands = json.loads(panel.read_text())
    points = [t["position"] for t in commands[goal]["targets"]]
    member_release = root.parent / "membership_prospective_all_20261201_r1/release.sha256"
    capture = root.parent / "occurrence_projection_20261203_r1/release.sha256"
    branch = root.parent / "occurrence_branches_20261203_r1"
    replica = seed - 847000
    binding = [digest(root / "pose_belief.sha256"), digest(panel), digest(member_release),
               goal, seed, digest(capture)]
    paths = read_packet(root / "pose_belief" / f"{goal}_{seed}", binding)
    original_binding = [digest(root / "branch_control.sha256"), *binding[1:5], replica,
                        digest(branch / f"replica_{replica}/receipt.json")]
    original = read_packet(root / "branch_control" / f"{replica}_{goal}_{seed}", original_binding)
    for a, b in zip(paths[:2], original[:2]):
        assert all(a[k] == b[k] for k in ("actions", "winners", "position", "physical", "native_done", "pose_fallback"))
    modes = ("pose_graph", "visual_graph", "belief_graph")
    assert [(p["mode"], p["choice"]) for p in paths] == [(m, c) for m in modes for c in (0, 1)]
    return dict(binding=binding, oracle_parity=True, rows=[
        dict(mode=p["mode"], choice=p["choice"], times=p["physical"]["times"],
             **summarize_command(p, points)) for p in paths
    ])


def summarize_panel(root):
    modes = ("pose_graph", "visual_graph", "belief_graph")
    counts = {mode: {"eligible": 0, "intended_first": 0, "rival_first": 0, "neither": 0,
                     "eventual_target": 0, "graph_entries": 0} for mode in modes}
    rows = []
    by_seed = {}
    for seed in range(847000, 847004):
        by_seed[seed] = {m: {"intended_first": 0, "rival_first": 0, "eligible": 0} for m in modes}
        for goal in range(16):
            packet = run(root, goal, seed)
            rows.append(dict(goal=goal, seed=seed, **packet))
            for row in packet["rows"]:
                if row["outcome"] == "already_inside":
                    continue
                m = row["mode"]
                counts[m]["eligible"] += 1
                counts[m][row["outcome"]] += 1
                counts[m]["eventual_target"] += int(row["target_arrived"])
                counts[m]["graph_entries"] += int(row["outcome"] == "intended_first" and
                                                  row["entry_action"] == "graph")
                by_seed[seed][m]["eligible"] += 1
                if row["outcome"] in ("intended_first", "rival_first"):
                    by_seed[seed][m][row["outcome"]] += 1
    return dict(rows=rows, pooled=counts, by_seed=by_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("goal", type=int, nargs="?", choices=range(16))
    parser.add_argument("seed", type=int, nargs="?")
    args = parser.parse_args()
    if (args.goal is None) != (args.seed is None):
        parser.error("Provide both a goal and seed, or neither to score the panel")
    result = summarize_panel(args.root) if args.goal is None else run(args.root, args.goal, args.seed)
    print(json.dumps(result, indent=2))

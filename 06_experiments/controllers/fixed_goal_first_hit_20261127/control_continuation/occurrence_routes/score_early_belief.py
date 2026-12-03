"""Verify exact baseline parity and score the native tie-break comparison."""
import argparse
import json
from pathlib import Path

from score_belief_control import run as score_original
from score_branch_control import summarize_command
from score_route_order import digest, read_packet


def run(root, goal, seed):
    baseline = score_original(root, goal, seed)
    original = read_packet(root / "pose_belief" / f"{goal}_{seed}", baseline["binding"])[-2:]
    binding = [digest(root / "early_belief_r2.sha256"), *baseline["binding"][1:]]
    paths = read_packet(root / "early_belief" / f"{goal}_{seed}", binding)
    assert [(p["mode"], p["choice"]) for p in paths] == [
        (mode, choice) for mode in ("belief_graph", "early_belief_graph") for choice in (0, 1)
    ]
    assert original == paths[:2]
    points = [t["position"] for t in json.loads((root / "physical_panel.json").read_text())[goal]["targets"]]
    assert all(p["position"][0] == paths[0]["position"][0] for p in paths)
    return dict(binding=binding, baseline_parity=True, rows=[
        dict(mode=p["mode"], choice=p["choice"], times=p["physical"]["times"],
             changed_actions=sum(a != b for a, b in zip(p["actions"], original[p["choice"]]["actions"])),
             **summarize_command(p, points)) for p in paths
    ])


def panel(root):
    packets = [run(root, goal, seed) for seed in range(847000, 847004) for goal in range(16)]
    return dict(packets=packets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("goal", type=int, nargs="?", choices=range(16))
    parser.add_argument("seed", type=int, nargs="?")
    args = parser.parse_args()
    if (args.goal is None) != (args.seed is None):
        parser.error("Provide both a goal and seed, or neither to score the panel")
    result = panel(args.root) if args.goal is None else run(args.root, args.goal, args.seed)
    print(json.dumps(result, indent=2))

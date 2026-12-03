"""Verify exact baseline parity and score the native archive-coverage intervention."""
import argparse
import json
from pathlib import Path

from score_belief_control import run as score_original
from score_branch_control import summarize_command
from score_route_order import digest, read_packet


def run(root, replica, goal, seed):
    baseline = score_original(root, goal, seed)
    original = read_packet(root / "pose_belief" / f"{goal}_{seed}", baseline["binding"])[-2:]
    source = root.parent / "occurrence_spread_20261203_r1" / f"replica_{replica}" / "receipt.json"
    binding = [digest(root / "spread_execution_r1.sha256"), *baseline["binding"][1:], replica, digest(source)]
    paths = read_packet(root / "spread_execution" / f"{replica}_{goal}_{seed}", binding)
    assert original == paths[:2]
    assert [(p["mode"], p["choice"]) for p in paths] == [
        (mode, choice) for mode in ("belief_graph", "concentrated_graph", "spread_graph")
        for choice in (0, 1)
    ]
    points = [t["position"] for t in json.loads((root / "physical_panel.json").read_text())[goal]["targets"]]
    assert all(p["position"][0] == paths[0]["position"][0] for p in paths)
    return dict(binding=binding, baseline_parity=True, rows=[
        dict(mode=p["mode"], choice=p["choice"], times=p["physical"]["times"],
             changed_actions=sum(a != b for a, b in zip(p["actions"], original[p["choice"]]["actions"])),
             **summarize_command(p, points)) for p in paths
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("replica", type=int, nargs="?", choices=range(4))
    parser.add_argument("goal", type=int, nargs="?", choices=range(16))
    parser.add_argument("seed", type=int, nargs="?")
    args = parser.parse_args()
    selection = (args.replica, args.goal, args.seed)
    if all(value is None for value in selection):
        result = dict(packets=[run(args.archive, replica, goal, 847000 + replica)
                               for replica in range(4) for goal in range(16)])
    elif any(value is None for value in selection):
        parser.error("Provide replica, goal and seed together")
    else:
        result = run(args.archive, *selection)
    print(json.dumps(result, indent=2))

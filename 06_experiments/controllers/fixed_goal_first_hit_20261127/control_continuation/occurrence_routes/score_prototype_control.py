"""Audit observation-only graph control against the previous vision policy."""
import argparse
import json
from pathlib import Path

from score_branch_control import summarize_command
from score_route_order import digest, read_packet


def run(root, goal, seed):
    panel = root / "physical_panel.json"
    commands = json.loads(panel.read_text())
    points = [t["position"] for t in commands[goal]["targets"]]
    parent = root.parent
    member = parent / "membership_prospective_all_20261201_r1/release.sha256"
    capture = parent / "occurrence_projection_20261203_r1/release.sha256"
    binding = [digest(root / "prototype_graph.sha256"), digest(panel), digest(member),
               goal, seed, digest(capture)]
    paths = read_packet(root / "prototype_graph" / f"{goal}_{seed}", binding)
    prior = read_packet(root / "pose_belief" / f"{goal}_{seed}",
                        [digest(root / "pose_belief.sha256"), *binding[1:]])
    assert paths[:2] == prior[2:4]
    assert [(p["mode"], p["choice"]) for p in paths] == [
        (mode, choice) for mode in ("visual_graph", "prototype_graph") for choice in (0, 1)
    ]
    return dict(binding=binding, visual_control_parity=True, rows=[
        dict(mode=p["mode"], choice=p["choice"], times=p["physical"]["times"],
             **summarize_command(p, points)) for p in paths
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("goal", type=int, choices=range(16))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.goal, args.seed), indent=2))

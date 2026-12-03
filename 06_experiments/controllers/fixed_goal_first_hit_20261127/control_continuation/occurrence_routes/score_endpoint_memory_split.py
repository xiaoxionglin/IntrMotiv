"""Isolate planning and filtering effects while checking both sealed reference trajectories."""

import argparse
import json
from pathlib import Path

from score_branch_control import summarize_command
from score_endpoint_memory import run as score_memory
from score_route_order import digest, read_packet


MODES = ("arrival_events_graph", "uniform_memory_graph",
         "uniform_planner_only", "uniform_localizer_only")


def run(root, goal, seed):
    reference = score_memory(root, goal, seed)
    key = f"{goal}_{seed}"
    original = read_packet(root / "endpoint_memory" / key, reference["binding"])
    binding = [digest(root / "endpoint_memory_split_native_r1.sha256"), *reference["binding"][1:]]
    paths = read_packet(root / "endpoint_memory_split" / key, binding)
    expected = [(mode, choice) for mode in MODES for choice in (0, 1)]
    assert [(p["mode"], p["choice"]) for p in paths] == expected
    assert paths[:4] == original[:2] + original[-2:]
    points = [t["position"] for t in json.loads((root / "physical_panel.json").read_text())[goal]["targets"]]
    return dict(binding=binding, reference_parity=True, rows=[
        dict(mode=p["mode"], choice=p["choice"], times=p["physical"]["times"],
             changed_actions=sum(a != b for a, b in zip(p["actions"], paths[p["choice"]]["actions"])),
             **summarize_command(p, points)) for p in paths
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("goal", type=int, choices=range(16))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve(), args.goal, args.seed), indent=2))

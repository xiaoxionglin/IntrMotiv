"""Score matched control with equally sized replay and uniform memory."""
import argparse
import json
from pathlib import Path

from score_branch_control import summarize_command
from score_endpoint_prospective import read, source_binding
from score_endpoint_replay import collection_binding
from score_route_order import digest, read_packet


def run(root, goal, seed):
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    binding = [digest(root / "endpoint_memory_native_r1.sha256"), *source_binding(root, goal, seed),
               *collection_binding(collection)]
    paths = read_packet(root / "endpoint_memory" / f"{goal}_{seed}", binding)
    modes = ("arrival_events_graph", "replay_memory_graph", "uniform_memory_graph")
    assert [(p["mode"], p["choice"]) for p in paths] == [(mode, choice) for mode in modes for choice in (0, 1)]
    points = [t["position"] for t in json.loads((root / "physical_panel.json").read_text())[goal]["targets"]]
    baseline = [{k: v for k, v in p.items() if k != "start_sha256"} for p in read(root, goal, seed, points)]
    assert paths[:2] == baseline
    return dict(binding=binding, baseline_parity=True, rows=[
        dict(mode=p["mode"], choice=p["choice"], times=p["physical"]["times"],
             changed_actions=sum(a != b for a, b in zip(p["actions"], baseline[p["choice"]]["actions"])),
             **summarize_command(p, points)) for p in paths
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("goal", type=int, choices=range(16))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve(), args.goal, args.seed), indent=2))

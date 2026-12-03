"""Compare witnessed spatial edges on sealed memory-augmentation routes."""

import argparse
import json
from pathlib import Path

from collect_branches import training_tapes
from score_endpoint_memory import run as score_pair
from score_endpoint_replay import load_supplements
from score_native_support import SpatialSupport, cells, path_support
from score_route_order import read_packet


def edge_tally(path, base, extra):
    """Count newly witnessed hops through the first physical entry."""
    nodes = cells(path["position"])
    first = path["physical"]["first"]
    end = len(nodes) - 1 if first is None else path["physical"]["times"][first]
    hops = list(zip(nodes[:end], path["actions"][:end], nodes[1:end + 1], strict=True))
    added = [i + 1 for i, hop in enumerate(hops) if hop not in base.hops and hop in extra.hops]
    unsupported = sum(hop not in base.hops and hop not in extra.hops for hop in hops)
    return dict(decisions=end, first_newly_supported_decision=added[0] if added else None,
                newly_supported_hops=len(added), unsupported_by_either=unsupported)


def run(root):
    base = SpatialSupport(training_tapes(root))
    collection = root.parent / "occurrence_endpoint_replay_20261203_r2"
    extras = {f"{arm}_memory_graph": SpatialSupport(tapes)
              for arm, tapes in load_supplements(collection).items()}
    report = []
    for seed in range(847005, 847012):
        receipt = score_pair(root, 2, seed)
        paths = read_packet(root / "endpoint_memory" / f"2_{seed}", receipt["binding"])
        for path in paths:
            mode, choice = path["mode"], path["choice"]
            row = dict(seed=seed, mode=mode, choice=choice, physical=path["physical"],
                       base_support=path_support(path, base))
            if mode in extras:
                reference = paths[choice]
                divergence = next((i for i, (a, b) in
                                   enumerate(zip(path["actions"], reference["actions"])) if a != b), None)
                if divergence is not None:
                    assert path["position"][:divergence + 1] == reference["position"][:divergence + 1]
                row.update(first_changed_action=None if divergence is None else divergence + 1,
                           **edge_tally(path, base, extras[mode]))
            report.append(row)
    return dict(heading_pooled=True, binding=receipt["binding"], rows=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive.resolve()), indent=2))

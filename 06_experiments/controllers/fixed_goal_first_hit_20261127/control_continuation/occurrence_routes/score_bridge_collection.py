"""Audit closed-loop bridge sampling against both sealed exploration controls."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from bridge_actions import BridgeActions
from collect_branches import ARMS, BUDGET, REPLICATES, TAPES_PER_ARM
from pose_calibration import fold, transitions
from pose_support import count_fold
from score import tapes
from score_branches import digest, read_replica


def read_bridge(work, source, earlier, replica):
    control_receipt = earlier / f"replica_{replica}/receipt.json"
    root = work / f"replica_{replica}"
    archive = root / "tapes.npz"
    binding = [digest(work / "release.sha256"), digest(source / "release.sha256"),
               replica, digest(control_receipt)]
    receipt = json.loads((root / "receipt.json").read_text())
    assert receipt == dict(binding=binding, files={"tapes.npz": digest(archive)})
    with np.load(archive) as a:
        return [{k: a[f"bridge_{t}_{k}"] for k in ("actions", "position", "rotation")}
                for t in range(TAPES_PER_ARM)]


def score(work, replicas):
    source = work.parent / "occurrence_bank_20261203_r1"
    earlier = work.parent / "occurrence_branches_20261203_r1"
    panel = [r for r in json.loads((source / "physical_panel.json").read_text()) if len(r["targets"]) == 2]
    all_tapes = list(tapes(source))
    archive = [(min(block, 44), t) for block, t in all_tapes]
    model = BridgeActions(t for block, t in all_tapes if block < 44)
    calibration = [(block, transitions(t, 100)) for block, t in archive]
    binding = [digest(earlier / "release.sha256"), digest(source / "release.sha256")]
    outputs = []
    for replica in replicas:
        controls = read_replica(earlier, binding, replica)
        bridge = read_bridge(work, source, earlier, replica)
        for t, packet in enumerate(bridge):
            assert len(packet["actions"]) == BUDGET
            for key in ("position", "rotation"):
                assert all(np.array_equal(packet[key][0], controls[a][t][key][0]) for a in ARMS)
        for mode, packets in {**controls, "bridge": bridge}.items():
            additional = [(-1, transitions(p, 100)) for p in packets]
            edges = Counter((origin, successor) for _, rows in additional for origin, _, successor in rows)
            gain = {edge: model.gain(*edge) for edge in edges}
            probe = fold(calibration + additional, 44, condition_on_previous=False)
            reach = count_fold(archive + [(-1, p) for p in packets], panel, 44, 100)
            outputs.append(dict(replica=replica, mode=mode, decisions=sum(edges.values()),
                                bridge_gain=sum(gain.values()),
                                bridge_gain_counting_revisits=sum(gain[e] * n for e, n in edges.items()),
                                positive_edges=sum(g > 0 for g in gain.values()),
                                probe=probe, query_pairs=sum(r["queries"] for r in reach),
                                graph_paths=sum(r["graph"] for r in reach)))
    return dict(control_release=binding[0], bridge_release=digest(work / "release.sha256"), rows=outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(score(args.work, [0] if args.preflight_only else REPLICATES), indent=2))

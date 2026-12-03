"""Check adjacent-heading action transfer on held-out reward-free paths."""
import argparse
from collections import Counter
import json
from pathlib import Path

from heading_backoff import HeadingBackoff
from pose_support import pose_key
from score import tapes


def audit(root):
    data = list(tapes(root))
    model = HeadingBackoff(t for b, t in data if b < 44)
    reports = {}
    for block, tape in data:
        if block < 44:
            continue
        nodes = pose_key(tape["position"], tape["rotation"][:, 1], model.width)
        for origin, action, successor in zip(nodes[:-1], tape["actions"], nodes[1:], strict=True):
            status = model.status(origin, action)
            by_status = reports.setdefault(block, {}).setdefault(status, {})
            for name, shift in (("retain", False), ("shift", True)):
                counts = by_status.setdefault(name, Counter())
                predicted = model.outcomes(origin, action, shift_heading=shift)
                mass = sum(predicted.values())
                counts["queries"] += 1
                counts["observed_destination"] += successor in model.nodes
                if not mass:
                    continue
                counts["predicted"] += 1
                counts["true_successor"] += successor in predicted
                counts["true_cell"] += any(key[:2] == successor[:2] for key in predicted)
                counts["successor_mass"] += predicted[successor] / mass
                counts["cell_mass"] += sum(n for k, n in predicted.items() if k[:2] == successor[:2]) / mass
                counts["unresolved_mass"] += sum(n for k, n in predicted.items() if k not in model.nodes) / mass
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2))

"""Audit graph support on the selected fresh-start DG2 pose intervention."""
import argparse
from collections import Counter
import json
from pathlib import Path

from score import tapes
from score_event_localization import run as score_pair
from score_native_support import SpatialSupport, path_support
from score_route_order import read_packet


def audit(root):
    support = SpatialSupport(tape for block, tape in tapes(root) if block < 44)
    result, totals = [], {}
    for seed in range(847005, 847012):
        packet = score_pair(root, 2, seed)
        assert packet["baseline_parity"]
        paths = read_packet(root / "event_localization" / f"2_{seed}", packet["binding"])
        for path, outcome in zip(paths, packet["rows"], strict=True):
            if path["choice"] != 0:
                continue
            counts = path_support(path, support)
            key = path["mode"]
            for window, values in counts.items():
                totals.setdefault(key, {}).setdefault(window, Counter()).update(values)
            result.append(dict(seed=seed, mode=key, arrived=outcome["target_arrived"], counts=counts))
    return dict(pooled=totals, rows=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive.resolve()), indent=2))

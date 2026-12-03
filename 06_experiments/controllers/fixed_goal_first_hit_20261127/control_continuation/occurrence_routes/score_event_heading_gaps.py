"""Separate missing spatial cells from missing headings on sealed visual paths."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from pose_support import pose_key
from score import tapes
from score_event_localization import run
from score_route_order import read_packet


def audit(root):
    spatial = {key[:2] for block, tape in tapes(root) if block < 44
               for key in pose_key(tape["position"], tape["rotation"][:, 1], 100)}
    pooled, records = Counter(), []
    for goal in (0, 4, 13):
        packet = run(root, goal, 847000)
        assert packet["baseline_parity"]
        paths = read_packet(root / "event_localization" / f"{goal}_847000", packet["binding"])[:2]
        for path in paths:
            trace = path["localization"]
            times = path["physical"]["times"]
            stop = min((t for t in times if t is not None), default=len(trace))
            positions = np.asarray(path["position"][:stop])
            cells = np.floor(positions / 100 + .5).astype(int)
            counts = Counter()
            for cell, step in zip(cells, trace[:stop], strict=True):
                status = step["status"]
                if status == "unknown":
                    status = "absent_heading" if tuple(cell) in spatial else "absent_cell"
                counts[status] += 1
            pooled.update(counts)
            records.append(dict(goal=goal, choice=path["choice"], counts=counts))
    return dict(pooled=pooled, rows=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive.resolve()), indent=2))

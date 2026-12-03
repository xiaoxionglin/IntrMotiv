"""Measure whether extra reward-free samples connect held-out target requests."""
import argparse
import json
from pathlib import Path

from collect_branches import REPLICATES
from pose_support import count_fold
from score import tapes
from score_branches import digest, read_replica


def run(work):
    source = work.parent / "occurrence_bank_20261203_r1"
    panel = [r for r in json.loads((source / "physical_panel.json").read_text()) if len(r["targets"]) == 2]
    binding = [digest(work / "release.sha256"), digest(source / "release.sha256")]
    primary = list(tapes(source))
    archive = [(min(block, 44), tape) for block, tape in primary]

    def summarize(rows):
        totals = ("queries", "origin_supported", "suffix", "graph", "added")
        return {key: sum(row[key] for row in rows) for key in totals}

    report = [dict(mode="base", **summarize(count_fold(archive, panel, 44, 100)))]
    for replica in REPLICATES:
        for mode, packets in read_replica(work, binding, replica).items():
            rows = count_fold(archive + [(-1, p) for p in packets], panel, 44, 100)
            report.append(dict(replica=replica, mode=mode, **summarize(rows)))
    return dict(binding=binding, rows=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.work), indent=2))

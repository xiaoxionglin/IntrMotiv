"""Export per-path first events from the certified partial analysis receipts."""
import csv
import gzip
import json
from pathlib import Path
import sys

from describe import AUDIT, NPZ, GOALS, SOURCES, ag, field_arrivals

base = Path(sys.argv[1])
field = field_arrivals.load_field(AUDIT, NPZ, len(GOALS))
for cohort in ("main_r1", "stationary_projected_r1"):
    directory = base / cohort
    report = json.loads((directory / "report.json").read_text())
    assert report["schema"] == "intrmotiv/partial-established-shard-description/v1"
    assert report["included_sources"] == SOURCES and report["excluded_sources"] == [12, 13, 14, 15]
    path = directory / "first_events.csv.gz"
    count = 0
    with gzip.open(path, "xt") as stream:
        writer = None
        for receipt in report["input_receipts"]:
            for row in ag.iter_certified_trial_rows(receipt):
                if row["commanded"]:
                    for event in field_arrivals.classify_path(row, len(GOALS), field):
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=event)
                            writer.writeheader()
                        writer.writerow(event)
                        count += 1
    assert count == report["unique_paths"] * len(GOALS)
    (directory / "first_events_receipt.json").write_text(json.dumps(dict(
        schema="intrmotiv/partial-first-event-export/v1", report_sha256=ag.file_hash(directory/"report.json"),
        count=count, bytes=path.stat().st_size, sha256=ag.file_hash(path),
        exporter_sha256=ag.file_hash(__file__)), indent=2)+"\n")

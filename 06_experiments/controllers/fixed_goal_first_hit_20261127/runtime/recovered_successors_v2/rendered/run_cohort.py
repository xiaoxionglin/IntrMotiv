"""Run the five canonical reducers and package light outputs for one complete cohort."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

COHORT_DIR = {"original": "main_r1", "stationary": "stationary_projected_r1"}


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=COHORT_DIR)
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args()
    launch = Path(__file__).resolve().parent
    cohort_root = launch.parent / COHORT_DIR[args.cohort]
    output = cohort_root / "full_analysis_recovery_v2"
    aggregate = output / "aggregate/aggregate.json"
    common = json.loads((launch/"environment.json").read_text())
    shards = [cohort_root / name for name in ("evaluation_sources_00", "evaluation_sources_01",
                                              "evaluation_sources_02", "evaluation_sources_03_union_v2")]
    field = ["--field-audit", launch / "field_reuse_audit.json", "--field-npz", common["field_npz"]]
    commands = [
        ("aggregate_evaluation", ["--shards", *shards, "--output", aggregate.parent]),
        ("trace_analysis", ["--aggregate", aggregate, *field, "--output", output/"traces"]),
        ("command_metrics", ["--aggregate", aggregate, "--output", output/"command_metrics.json"]),
        ("field_arrivals", ["--aggregate", aggregate, *field, "--output", output/"fields"]),
        ("plot_evaluation", ["--aggregate", aggregate, "--traces", output/"traces/summary.json", "--output", output/"figures"]),
    ]
    commands = [[sys.executable, "-m", "hpc_runs.first_hit_control."+module, *map(str, argv)] for module, argv in commands]
    if args.print_only:
        print(json.dumps(commands,indent=2))
        return
    job_id = os.environ["SLURM_JOB_ID"]
    workspace = Path("/work/classic/fr_xl1014-corridor-geometry")
    if workspace not in output.resolve().parents or not all((p/"summary.json").is_file() for p in shards):
        raise ValueError("Require allocated workspace and all four completed shard summaries")
    output.mkdir()
    for command in commands:
        subprocess.run(command, check=True)
    raw = output/"fields/first_events.csv"
    expected = json.loads((output/"fields/summary.json").read_text())["events_sha256"]
    assert sha(raw) == expected
    compressed = raw.with_suffix(".csv.gz")
    with raw.open("rb") as reader, compressed.open("xb") as out:
        with gzip.GzipFile(fileobj=out,mode="wb",mtime=0) as writer:
            shutil.copyfileobj(reader,writer)
    # Include only portable result tables, receipts and PNGs. Original
    # JSONL paths, spatial arrays and all vector plot families stay on NEMO.
    include = ["aggregate/aggregate.json", "aggregate/protocol.json", "aggregate/per_goal.csv",
               "aggregate/source_target.csv", "aggregate/competing_targets.csv", "command_metrics.json",
               "traces/summary.json", "fields/summary.json", "fields/first_events.csv.gz", "figures/mapping.json"]
    figures = json.loads((output/"figures/mapping.json").read_text())
    for name, checksum in figures["outputs"].items():
        if name.endswith(".png"):
            assert sha(output/"figures"/name) == checksum
            include.append("figures/"+name)
    receipt = dict(schema="intrmotiv/recovered-full-analysis/v1", cohort=args.cohort, job_id=job_id,
                   commands=commands, input_summaries={str(p):sha(p/"summary.json") for p in shards},
                   source_manifest_sha256=sha(launch/"source.sha256"), uncompressed_events_sha256=expected,
                   outputs={p:dict(bytes=(output/p).stat().st_size,sha256=sha(output/p)) for p in include})
    (output/"retrieval.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__ == "__main__":
    main()

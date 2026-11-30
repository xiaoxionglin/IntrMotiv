"""Build the four-source compatibility view from frozen source-sharded executions."""
import argparse
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

from hpc_runs.first_hit_control.aggregate_evaluation import file_hash, read_shard
from hpc_runs.first_hit_control.dmlab_evaluate import summarize_rows
from hpc_runs.first_hit_control.reused_control import certify_retained_starts


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def decision_counts(shards, horizon, prefix_cap, budget):
    trial_steps, discovery = [], []
    for shard in shards:
        panel = torch.load(shard.directory / "matched_starts.pt", weights_only=True, map_location="cpu")
        _, starts, _ = certify_retained_starts(shard, panel)
        steps = sum(len(starts[row["source"], row["repeat"]]["prefix"]) + row["elapsed"] for row in shard.rows
                    if row["commanded"] and row["issued"])
        trial_steps.append(steps)
        discovery.append(shard.summary["decisions"] - steps)
    if len(set(discovery)) != 1 or not 0 <= discovery[0] <= shards[0].summary["config"]["discovery_episodes"] * prefix_cap:
        raise ValueError("Singletons must reproduce the same fixed discovery decision cost")
    logical = sum(trial_steps) + discovery[0]
    config = shards[0].summary["config"]
    worst = (config["discovery_episodes"] * prefix_cap + len(shards) * config["repeats"] *
             len(shards[0].summary["eligible_targets"]) * 2 * (prefix_cap + horizon))
    if logical > worst or worst > budget:
        raise ValueError("Combined source panel exceeds original physical decision cap")
    return dict(logical_decisions=logical, physical_decisions=sum(trial_steps) + sum(discovery),
                additional_repeated_discovery_decisions=sum(discovery[1:]), discovery_per_process=discovery,
                trial_decisions_per_process=trial_steps, logical_upper_bound=worst, original_cap=budget)


def merge(bundle_path, frozen_anchors_path, destination):
    bundle = json.loads(bundle_path.read_text())
    panel = bundle["original_logical_source_panel"]
    if bundle["schema"] != "intrmotiv/single-source-native-recovery/v1" or panel != [12, 13, 14, 15]:
        raise ValueError("Expected declared recovery of the original fourth source group")
    main = Path(bundle["main_root"])
    if destination.parent != main or destination.exists():
        raise ValueError("Require a new sibling of original full native shard outputs")
    anchors = json.loads(frozen_anchors_path.read_text())
    anchors_loaded = []
    for i in range(3):
        src = main / f"evaluation_sources_{i:02d}"
        s = read_shard(src)
        if (s.summary["source_panel"] != list(range(4*i,4*i+4)) or
                s.receipt["summary_sha256"] != anchors[src.name]["summary_sha256"] or
                s.receipt["trials_sha256"] != anchors[src.name]["trials_sha256"]):
            raise ValueError("Completed unaffected baseline differs from pinned receipt")
        if anchors_loaded and s.identity != anchors_loaded[0].identity:
            raise ValueError("Unaffected baseline scientific identities disagree")
        anchors_loaded.append(s)
    ref = anchors_loaded[0]
    if ref.manifest["source_root"] != bundle["source_release"]:
        raise ValueError("Wrong frozen native evaluator release")
    input_receipts, singletons = [], []
    if [job['source'] for job in bundle['jobs']] != panel:
        raise ValueError("Required declared singleton source order")
    for job in bundle["jobs"]:
        src = Path(job["argv"][job["argv"].index("--output") + 1])
        if src.parent != main:
            raise ValueError("Unexpected original recovery directory")
        shard = read_shard(src)
        if (shard.identity != ref.identity or shard.summary["source_panel"] != [job["source"]]
                or shard.summary["discovery_budget_exhausted"]):
            raise ValueError("Singleton differs from original scientific cohort or discovery cap")
        input_receipts.append(shard.receipt)
        singletons.append(shard)
    config = dict(ref.summary["config"], focus_sources=panel)
    counts = decision_counts(singletons, config["horizon"], config["prefix_cap"], bundle["original_guard"])
    rows = [row for shard in singletons for row in shard.rows]
    with tempfile.TemporaryDirectory(dir=main, prefix=".virtual-recovery-") as temporary:
        out = Path(temporary) / "payload"
        out.mkdir()
        starts, start_receipts = {}, []
        with (out / "trials.jsonl").open("xb") as stream:
            for shard in singletons:
                path = shard.directory / "trials.jsonl"
                with path.open("rb") as inp:
                    shutil.copyfileobj(inp, stream, length=1024 * 1024)
                saved = torch.load(shard.directory / "matched_starts.pt", weights_only=True, map_location="cpu")
                if set(saved) - set(shard.summary["source_panel"]):
                    raise ValueError("Unexpected source in matched starts")
                _, _, checked = certify_retained_starts(shard, saved)
                starts.update(saved)
                start_receipts.extend(checked)
        torch.save(starts, out / "matched_starts.pt")
        provenance = dict(schema="intrmotiv/derived-original-shard-union/v1",
                          description="Compatibility view of four completed singleton jobs, built after their executions.",
                          original_failed_job=bundle["original_job"], recovery_bundle_sha256=file_hash(bundle_path),
                          unchanged_control_receipts=[s.receipt for s in anchors_loaded], input_receipts=input_receipts,
                          start_signatures=start_receipts, decisions=counts)
        write_json(out / "source_union.json", provenance)
        derived = dict(schema=provenance["schema"], source_union_sha256=file_hash(out / "source_union.json"))
        first = singletons[0]
        shutil.copytree(first.directory / "source_snapshot", out / "source_snapshot")
        manifest = dict(first.manifest, evaluation_config=config, derived_from_completed_shards=derived)
        write_json(out / "pre_run_manifest.json", manifest)
        starts_expected = [(s, r) for s in panel for r in range(config["repeats"])]
        summary = dict(first.summary, config=config, source_panel=panel,
                       missing=[item for shard in singletons for item in shard.summary["missing"]],
                       decisions=counts["logical_decisions"], physical_decisions=counts["physical_decisions"],
                       derived_from_completed_shards=derived, trials_sha256=file_hash(out / "trials.jsonl"),
                       matched_starts_sha256=file_hash(out / "matched_starts.pt"),
                       outcomes=summarize_rows(rows, goal_vocabulary=first.identity["goal_vocabulary"],
                                               declared_starts=starts_expected, observed_targets=first.identity["observed_targets"]))
        write_json(out / "summary.json", summary)
        validated = read_shard(out)
        if validated.identity != ref.identity or validated.rows != rows:
            raise ValueError("Derived view changed original identity or trial rows")
        _, _, verified = certify_retained_starts(validated, torch.load(out / "matched_starts.pt", weights_only=True))
        if verified != start_receipts:
            raise ValueError("Merged starts differ from original exact signatures")
        if any(read_shard(s.directory).receipt != s.receipt for s in [*anchors_loaded, *singletons]):
            raise ValueError("Original artifacts changed during union")
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(out, destination)
    print(json.dumps(dict(output=str(destination), derived_from_completed_shards=derived, decisions=counts)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("anchors", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    merge(a.bundle, a.anchors, a.destination)

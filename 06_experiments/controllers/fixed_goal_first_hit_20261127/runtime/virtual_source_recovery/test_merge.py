"""Round-trip an issued/missing native-format panel and its original receipts."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil

import pytest
import torch
from hpc_runs.first_hit_control.aggregate_evaluation import file_hash, read_shard
from hpc_runs import test_first_hit_aggregate_evaluation as fixtures

spec = importlib.util.spec_from_file_location("test_union_adapter", Path(__file__).with_name("merge.py"))
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def panel_shard(path, template, panel, all_missing=False):
    shutil.copytree(template, path)
    manifest = json.loads((path / "pre_run_manifest.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    config = dict(summary["config"], focus_sources=panel)
    manifest["evaluation_config"] = config
    summary.update(config=config, source_panel=panel, decisions=3, missing=[], discovery_budget_exhausted=False)
    starts, lines = {}, []
    for src in panel:
        missing = all_missing or src == 15
        if not missing:
            starts[src] = [dict(source=src, repeat=0, seed=41000, prefix=[1],
                signature={k:torch.tensor([src]) for k in ("__position","__rotation","__state","rgb")})]
        for row in fixtures.artificial_rows(0, missing=missing):
            row["source"] = src
            row["initially_at_target"] = src == row["target"]
            row["initially_at_command"] = src == row["command"]
            if not missing:
                # Noninitial commands go directly to their target.
                hit_time = 0 if row["initially_at_target"] else (1 if row["commanded"] else None)
                elapsed = int(not row["initially_at_command"])
                row.update(hit_time=hit_time, hit=hit_time is not None, elapsed=elapsed,
                    command_hit=True, exclusive_hit=hit_time is not None, exclusive_hit_time=hit_time,
                    prefix_seed=41000, prefix_actions=[1], executed_actions=[0]*elapsed)
                if row["commanded"]:
                    summary["decisions"] += 1+elapsed
            lines.append(json.dumps(row))
        if missing:
            summary["missing"].append(dict(source=src, repeat=0, reason="start_not_discovered"))
    (path / "trials.jsonl").write_text("\n".join(lines)+"\n")
    torch.save(starts, path / "matched_starts.pt")
    for key, name in (("trials_sha256","trials.jsonl"),("matched_starts_sha256","matched_starts.pt")):
        summary[key] = file_hash(path/name)
    fixtures.write_json(path / "pre_run_manifest.json", manifest)
    fixtures.write_json(path / "summary.json", summary)


def test_lossless_singleton_union(tmp_path):
    helper = fixtures.AggregateEvaluationTests()
    helper.setUp()
    try:
        template = helper.shard(0)
        root = tmp_path
        anchors = {}
        for i in range(3):
            path = root / f"evaluation_sources_{i:02d}"
            panel_shard(path, template, list(range(4*i,4*i+4)), all_missing=True)
            receipt = read_shard(path).receipt
            anchors[path.name] = {k:receipt[k] for k in ("trials_sha256","summary_sha256")}
        paths = []
        for src in range(12,16):
            path = root / f"singleton_{src}"; paths.append(path)
            panel_shard(path, template, [src])
        inputs = [{"source":src,"argv":["--output",str(p)]} for src,p in zip(range(12,16),paths)]
        bundle = dict(schema="intrmotiv/single-source-native-recovery/v1", main_root=str(root),
                      original_logical_source_panel=list(range(12,16)), jobs=inputs,
                      original_guard=1000, original_job="1", source_release=str(helper.runtime))
        b, a, out = (root/n for n in ("bundle","anchors","union"))
        fixtures.write_json(a,anchors); fixtures.write_json(b,bundle)
        adapter.merge(b,a,out)
        union = read_shard(out)
        provenance = json.loads((out/"source_union.json").read_text())
        assert len(provenance["input_receipts"]) == 4 and len(provenance["unchanged_control_receipts"]) == 3
        assert provenance["decisions"]["additional_repeated_discovery_decisions"] == 9
        assert union.summary["physical_decisions"] == union.summary["decisions"] + 9
        assert union.summary["missing"] == [dict(source=15,repeat=0,reason="start_not_discovered")]
        assert (out/"trials.jsonl").read_bytes() == b"".join((p/"trials.jsonl").read_bytes() for p in paths)
        assert union.summary["derived_from_completed_shards"]["source_union_sha256"] == file_hash(out/"source_union.json")
        with pytest.raises(ValueError, match="new sibling"):
            adapter.merge(b,a,out)
        mutated = deepcopy(anchors); mutated["evaluation_sources_01"]["trials_sha256"] = "0"*64
        fixtures.write_json(a, mutated)
        with pytest.raises(ValueError, match="differs from pinned"):
            adapter.merge(b,a,root/"other")
    finally:
        helper.doCleanups()

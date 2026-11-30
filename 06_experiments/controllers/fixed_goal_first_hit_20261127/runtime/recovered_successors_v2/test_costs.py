"""Round-trip native singleton certificates plus shared recovery cost bounds."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from hpc_runs.first_hit_control.aggregate_evaluation import file_hash

spec = importlib.util.spec_from_file_location("mixed_source_union", Path(__file__).with_name("merge.py"))
merger = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merger)


def bind_recovery(root, path, job, recovery):
    plan_path=root/"launch_plan.json"
    work=root/"work"
    work.mkdir(exist_ok=True)
    merger.write(work/"plan.json",dict(sources=[13,14]))
    merger.write(plan_path,dict(work=str(work),outputs={str(i):str(root/path.name.replace(str(job["source"]),str(i))) for i in (13,14)},
                                local_files={"adapter.py":"c"*64}))
    job.update(mode="command_blocks",recovery_launch=str(plan_path), recovery_launch_sha256=file_hash(plan_path))
    recovery.update(source=job["source"],work=str(work),plan_sha256=file_hash(work/"plan.json"),adapter_sha256="c"*64)
    merger.write(path/"recovery_receipt.json",recovery)


class CostTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.jobs = []
        self.logical = dict(discovery_per_process=[100]*4, trial_decisions_per_process=[12,13,14,15],
                            logical_decisions=154,original_cap=1000,logical_upper_bound=900)
        for i in range(12,16):
            d = Path(self.temp.name)/str(i)
            d.mkdir()
            job=dict(source=i,argv=["--output",str(d)])
            summary = {}
            if i in (12,15):
                job.update(mode="native",job_id=str(1000+i))
            else:
                cost=dict(shared_scan_id="a"*64,shared_scan_decisions=20,reference_discovery_decisions=100,
                          trial_decisions=i,shared_scan_physical=dict(lower=20,upper=22,unfinished_attempts=1),
                          trial_physical=dict(lower=i,upper=i+2,unfinished_attempts=1))
                bind_recovery(Path(self.temp.name),d,job,dict(schema="intrmotiv/exact-command-block-recovery/v1", source=i, plan_sha256="c"*64, discovery_receipt_sha256="a"*64, costs=cost))
                summary["derived_from_command_recovery"]={"recovery_receipt_sha256":file_hash(d/"recovery_receipt.json")}
            merger.write(d/"summary.json",summary)
            job["summary_sha256"]=file_hash(d/"summary.json")
            self.jobs.append(job)

    def test_count_shared_scan_once_and_bound_aborted_attempts(self):
        c, rows=merger.execution_costs(self.logical,self.jobs)
        self.assertEqual(len(rows),4)
        self.assertEqual((c["physical_decisions_lower"],c["physical_decisions_upper"]),(274,280))
        self.assertIsNone(c["physical_decisions"])
        self.assertEqual(c["logical_decisions"],154)

    def test_changed_native_summary_rejected(self):
        self.jobs[0]["summary_sha256"]="b"*64
        with self.assertRaisesRegex(ValueError,"changed"):
            merger.execution_costs(self.logical,self.jobs)

    def test_receipt_disagrees_with_actual_trial(self):
        changed=deepcopy(self.logical)
        changed["trial_decisions_per_process"][1]+=1
        with self.assertRaisesRegex(ValueError,"differs"):
            merger.execution_costs(changed,self.jobs)


def test_native_reader_accepts_mixed_union(tmp_path):
    from hpc_runs import test_first_hit_aggregate_evaluation as fixtures
    from hpc_runs.first_hit_control.aggregate_evaluation import read_shard

    here = Path(__file__).parent
    fixture_path = here/"fixture_panel.py"
    old_merge = here/"original_merge.py"
    if not fixture_path.exists():
        fixture_path = here.parent/"virtual_source_recovery/test_merge.py"
        old_merge = fixture_path.with_name("merge.py")
    fixture_spec = importlib.util.spec_from_file_location("native_panel_fixture",fixture_path)
    panel = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(panel)
    helper = fixtures.AggregateEvaluationTests()
    helper.setUp()
    try:
        template = helper.shard(0)
        anchors = {}
        for i in range(3):
            path = tmp_path/f"evaluation_sources_{i:02d}"
            panel.panel_shard(path,template,list(range(4*i,4*i+4)),all_missing=True)
            receipt = read_shard(path).receipt
            anchors[path.name] = {k:receipt[k] for k in ("trials_sha256","summary_sha256")}
        jobs = []
        for i in range(12,16):
            path = tmp_path/f"singleton_{i}"
            panel.panel_shard(path,template,[i])
            job=dict(source=i,argv=["--output",str(path)])
            if i in (12,15):
                job.update(mode="native",job_id=str(1000+i),summary_sha256=file_hash(path/"summary.json"))
            else:
                summary = merger.read(path/"summary.json")
                trials = summary["decisions"]-3
                costs=dict(shared_scan_id="b"*64,shared_scan_decisions=2,reference_discovery_decisions=3,
                    trial_decisions=trials,shared_scan_physical=dict(lower=2,upper=2,unfinished_attempts=[]),
                    trial_physical=dict(lower=trials,upper=trials,unfinished_attempts=[]))
                bind_recovery(tmp_path,path,job,dict(schema="intrmotiv/exact-command-block-recovery/v1", source=i, plan_sha256="c"*64, discovery_receipt_sha256="b"*64, costs=costs))
                summary["derived_from_command_recovery"]=dict(recovery_receipt_sha256=file_hash(path/"recovery_receipt.json"))
                merger.write(path/"summary.json",summary)
            jobs.append(job)
        a,b,out=(tmp_path/name for name in ("anchors.json","bundle.json","union"))
        merger.write(a,anchors)
        merger.write(b,dict(schema="intrmotiv/single-source-native-recovery/v1",main_root=str(tmp_path),
                   original_logical_source_panel=list(range(12,16)),jobs=jobs,original_guard=1000,original_job="1",
                   source_release=str(helper.runtime),legacy_merge_path=str(old_merge),
                   legacy_merge_sha256=file_hash(old_merge),prior_aborted_jobs=["1"]))
        merger.merge(b,a,out)
        combined=read_shard(out)
        prov=merger.read(out/"source_union.json")
        assert combined.summary["derived_from_completed_shards"]["source_union_sha256"] == file_hash(out/"source_union.json")
        assert len(prov["execution_receipts"])==4 and prov["prior_aborted_jobs"]==["1"]
        assert combined.summary["physical_decisions"] == combined.summary["decisions"] + 5
        assert (out/"trials.jsonl").read_bytes()==b"".join((Path(j["argv"][-1])/"trials.jsonl").read_bytes() for j in jobs)
    finally:
        helper.doCleanups()

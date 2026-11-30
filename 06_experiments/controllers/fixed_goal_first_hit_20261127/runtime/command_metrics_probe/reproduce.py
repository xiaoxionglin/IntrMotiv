"""Record the two-command parser/estimand probe from already saved native paths."""
from pathlib import Path
import json

from hpc_runs.first_hit_control.aggregate_evaluation import file_hash, iter_certified_trial_rows
from hpc_runs.first_hit_control.command_metrics import summarize

dest = Path(__file__).resolve().parent
runtime = dest.parent
baseline = runtime / "qualification_r3_results/evaluation_nonempty_prefix"
stationary = runtime / "stationary_launch_v3/completed_native_evidence/qualification_evaluation"
receipt = {}
for name, directory in (("baseline", baseline), ("stationary", stationary)):
    summary = json.loads((directory / "summary.json").read_text())
    assert summary["source_panel"] == [2] and summary["eligible_targets"] == [0, 1]
    assert summary["config"]["horizon"] == 64 and summary["config"]["repeats"] == 1
    receipt[name] = dict(directory=str(directory), summary_sha256=file_hash(directory / "summary.json"),
                         trials_sha256=summary["trials_sha256"])
receipt["stationary"].update(schema="intrmotiv/reused-control-evaluation/v1", imported_control=receipt["baseline"],
                             candidate_trials_file="candidate_trials.jsonl")
result = dict(schema="intrmotiv/two-command-timing-probe/v1", source=2, repeated_histories=1, horizon=64,
              commands=[0, 1], scope="Integration probe on the two qualification commands only.", cohorts={})
for label, spec in receipt.items():
    per_goal = summarize(iter_certified_trial_rows(spec), goals=[0, 1], sources=[2], repeats=1,
                         issued_targets=[0, 1], horizon=64)
    result["cohorts"][label] = dict(summary_sha256=spec["summary_sha256"], trials_sha256=spec["trials_sha256"],
                                    per_goal=per_goal)
result["implementation_sha256"] = {path.name:file_hash(path) for path in [
    Path(__file__), Path("hpc_runs/first_hit_control/command_metrics.py"),
    Path("hpc_runs/first_hit_control/aggregate_evaluation.py")]}
(dest / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")

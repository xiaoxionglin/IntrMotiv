"""Submit the reviewed canonical production manifest exactly once.

This is a release receipt adapter, not an alternative study or scheduler.
Interrupted or partial submission requires a separate explicit reconciliation;
the exclusive marker deliberately prevents an automatic second invocation.
"""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from hpc_runs.ca3_action_transport_80_20261113 import RUN_DESCRIPTION
from hpc_runs.intrmotiv_study import load_study
from hpc_runs.intrmotiv_study.submission import audit_submission
from sample_factory.launcher.run import launcher_argparser
from sample_factory.launcher.run_slurm import run_slurm


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--study-sha", required=True)
parser.add_argument("--runtime-commit", required=True)
args = parser.parse_args()
root = Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv")
release = root / "source_ca3_action_transport_20261113"
control = root / "SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/production_20261204"
spec = release / "hpc_runs/studies/ca3_action_transport_80_20261113.study.json"
study = load_study(spec)
assert study.fingerprint == args.study_sha and study.expected_runs == 80
assert study.study_metadata["release_ready"] is True
assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=release, text=True).strip() == args.runtime_commit
assert not subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=release, text=True).strip()

lock = (control / "submission.lock").open("a")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
assert not (control / "submission_started.json").exists()
review = json.loads((control / "release_review.json").read_text())
assert review["study_sha256"] == args.study_sha and review["runtime_commit"] == args.runtime_commit
assert review["production_cells"] == 80 and review["qualified_training_code_unchanged"]
for path, digest in review["artifacts"].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest, path
report = audit_submission(study, control / "launcher/jobs.tsv")
assert report["rows"] == 80 and not report["job_ids"]
with (control / "parser_certificate.json").open() as stream:
    parsed = json.load(stream)
assert parsed["study_sha256"] == args.study_sha and len(parsed["rows"]) == 80
for row in parsed["rows"]:
    assert not Path(row["destination"]).exists(), row["destination"]

queue = subprocess.check_output(["squeue", "-h", "-u", "fr_xl1014", "-o", "%i|%j|%T"], text=True)
history = subprocess.check_output(["sacct", "-X", "-u", "fr_xl1014", "-S", "2026-11-13",
                                   "--format=JobID,JobName%100,State,ExitCode", "-P"], text=True)
assert "ACT80_" not in queue and "ACT80_" not in history
(control / "queue_before_submission.txt").write_text(queue)
(control / "history_before_submission.txt").write_text(history)
launch = json.loads((control / "launcher/submission.json").read_text())["launcher_args"]
assert launch["run"] == "hpc_runs.ca3_action_transport_80_20261113"
launch["slurm_print_only"] = False
launcher_args = launcher_argparser(["--backend=slurm"]).parse_args(
    [f"--{key}={value}" for key, value in launch.items()])
for source, name in ((control / "launcher/jobs.tsv", "print_only_jobs.tsv"),
                     (control / "launcher/submission.json", "print_only_submission.json"),
                     (spec, "submitted_study.json")):
    shutil.copyfile(source, control / name)
with (control / "submission_started.json").open("x") as stream:
    json.dump(dict(**study.provenance(), runtime_commit=args.runtime_commit,
                   timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat()), stream, indent=2)
result = run_slurm(RUN_DESCRIPTION, launcher_args)
assert result == 0, result
report = audit_submission(study, control / "launcher/jobs.tsv", require_submitted=True)
assert report["rows"] == 80 and len(set(report["job_ids"])) == 80
(control / "submitted_audit.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))

"""Replay archived qualification trajectories through the field-event classifier."""
import argparse
from collections import Counter
import json
from pathlib import Path

from hpc_runs.first_hit_control import field_arrivals
from hpc_runs.first_hit_control.aggregate_evaluation import file_hash
from hpc_runs.first_hit_control.trace_analysis import load_field


def run(field_npz):
    runtime = Path(__file__).resolve().parents[1]
    audit_path = runtime / "field_reuse_audit.json"
    audit = json.loads(audit_path.read_text())
    field = load_field(audit_path, field_npz, 16)
    groups = [
        ("original_spawn", "qualification_r3_verification.json", "local_artifacts",
         "qualification_r3_results/evaluation", "trials.jsonl"),
        ("original_prefix", "qualification_r3_nonempty_prefix_verification.json", "artifacts_sha256",
         "qualification_r3_results/evaluation_nonempty_prefix", "trials.jsonl"),
        ("stationary_prefix", "stationary_launch_v3/completed_native_evidence/verification.json",
         "files_sha256", "qualification_evaluation", "candidate_trials.jsonl")]
    collected, files = [], {}
    for group, receipt_name, hash_key, folder, filename in groups:
        receipt_path = runtime / receipt_name
        receipt = json.loads(receipt_path.read_text())
        base = receipt_path.parent
        if not all(receipt["checks"].values()):
            raise ValueError("Failed qualification gate")
        files[receipt_name] = file_hash(receipt_path)
        for name in ("summary.json", filename):
            path = base / folder / name
            digest = file_hash(path)
            if digest != receipt[hash_key][folder + "/" + name]:
                raise ValueError("Archived qualification bytes differ")
            files[str(path.relative_to(runtime))] = digest
        directory = base / folder
        summary = json.loads((directory / "summary.json").read_text())
        if summary["trials_sha256"] != file_hash(directory / filename):
            raise ValueError("Summary and actual trials disagree")
        binding = (directory / "pre_run_manifest.json" if group == "stationary_prefix"
                   else runtime / "qualification_r3_results/fit/metadata.json")
        files[str(binding.relative_to(runtime))] = file_hash(binding)
        meta = json.loads(binding.read_text())
        config = meta.get("source_config_sha256") or meta["original_config_sha256"]
        if (meta["source_checkpoint_sha256"] != audit["artifacts"]["checkpoint"]["sha256"]
                or config != audit["artifacts"]["source_config"]["sha256"]):
            raise ValueError("Field archive and trace donor disagree")
        for line in (directory / filename).read_text().splitlines():
            row = json.loads(line)
            if row["commanded"]:
                events = list(field_arrivals.classify_path(row, 16, field))
                collected.extend(dict(group=group, **e) for e in events)
    return dict(scope="Native integration qualifications; two requested goals and two starts.",
                files_sha256=files, field_audit_sha256=file_hash(audit_path),
                field_npz_sha256=file_hash(field_npz), classifier_sha256=file_hash(field_arrivals.__file__),
                probe_sha256=file_hash(__file__), outcomes=dict(Counter(e["outcome"] for e in collected)),
                events=collected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("field_npz", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = run(args.field_npz)
    with args.output.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")

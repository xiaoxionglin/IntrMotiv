"""Validate staged original-source recovery inputs, then submit each reviewed script once."""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import shutil
import subprocess

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(stream.read()).hexdigest()

def save(path, obj):
    path.write_text(json.dumps(obj, indent=2)+"\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    bundle = json.loads((here / "bundle.json").read_text())
    root = Path(bundle["main_root"]).resolve(strict=True)
    expected_root = Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/main_r1")
    assert root == expected_root and here.parent == root
    verify_file = here / "verification.json"
    submit_file = here / "submission.json"
    if submit_file.exists():
        raise SystemExit("Submission already attempted; inspect existing evidence before any recovery")
    assert not (root / "evaluation_sources_03/summary.json").exists()
    assert digest(root/"launch/evaluate_03.sbatch") == bundle["original_script_sha256"]
    release_dir = Path(bundle["source_release"])
    release = json.loads((release_dir/"FIRST_HIT_RELEASE.json").read_text())
    for key in ("candidate_commit", "archive_sha256", "baseline_tree_sha256", "source_release"):
        assert release[key] == bundle["expected_release"][key], key
    for filename, value in {**release["files_sha256"], **release["model_files_sha256"]}.items():
        assert digest(release_dir/filename) == value, filename
    argv = bundle["original_command"]
    donor = Path(argv[argv.index("--checkpoint")+1])
    inputs = {root/"fit/metadata.json": "e441d73a2f305d7ebc839800b18c9cd4e0cd8fa95b9e1b89042a1c2ca1761ca0",
              root/"fit/adapter.pt": "c6e785876d3df748e5ab3c1d8bf8b5de98ce41cc0273f536dad08a17dd20e9ed",
              donor: argv[argv.index("--checkpoint-sha256")+1],
              Path(argv[argv.index("--run-dir")+1])/"config.json": "a18da40ae1fbbd428e8c61c8cefcb79827fd66fa3d1f8646ba7201369df563fd"}
    for path, expected in inputs.items():
        assert digest(path) == expected, path
    accounting = subprocess.check_output(["sacct","-X","-j","8950233,8950237","-P","-n","-o","JobID,State,ExitCode"], text=True)
    assert "8950233|COMPLETED|0:0" in accounting and "8950237|FAILED|134:0" in accounting, accounting
    for job in bundle["jobs"]:
        assert digest(here/job["script"]) == job["script_sha256"]
        subprocess.run(["bash","-n",str(here/job["script"])],check=True)
        assert not Path(job["output"]).exists()
    free = shutil.disk_usage(root).free
    gate = dict(parent_accounting=accounting, free_bytes=free, files_verified=len(release["files_sha256"]),
                model_files_verified=len(release["model_files_sha256"]), file_hashes={str(p):d for p,d in inputs.items()},
                validated_bundle_sha256=digest(here/"bundle.json"), original_partial_preserved=True)
    if not args.submit:
        save(verify_file, gate); print(json.dumps(gate)); return
    assert json.loads(verify_file.read_text())["validated_bundle_sha256"] == gate["validated_bundle_sha256"]
    result = dict(verified=gate, jobs=[])
    with submit_file.open("x") as stream: json.dump(result,stream)
    for job in bundle["jobs"]:
        command = ["sbatch","--parsable",str(here/job["script"])]
        proc = subprocess.run(command,capture_output=True,text=True)
        item = dict(source=job["source"],command=command,stdout=proc.stdout,stderr=proc.stderr,
                    returncode=proc.returncode,script_sha256=job["script_sha256"],
                    timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        result["jobs"].append(item)
        save(submit_file,result)
        proc.check_returncode()
        job_id = proc.stdout.strip().split(";")[0]
        assert job_id.isdigit()
        item["job_id"] = job_id
        save(submit_file,result)
    print(json.dumps(result))

if __name__ == "__main__":
    main()

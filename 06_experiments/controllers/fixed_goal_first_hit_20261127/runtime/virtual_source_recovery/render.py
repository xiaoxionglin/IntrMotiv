"""Render the post-recovery Slurm dependency stages from original immutable evidence."""
from pathlib import Path
import hashlib
import json
import shlex

root = Path(__file__).resolve().parent
runtime = root.parent
original = runtime / "original_source_recovery"
source = runtime / "stationary_launch_v3"
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
bundle = json.loads((original / "bundle.json").read_text())
submitted = json.loads((original / "submission.json").read_text())
assert submitted["verified"]["validated_bundle_sha256"] == sha(original / "bundle.json")
ids = [j["job_id"] for j in submitted["jobs"]]
assert len(set(ids)) == len(ids) == 4 and all(i.isdigit() for i in ids)
main = Path(bundle["main_root"]); candidate = main.parent / "stationary_projected_r1"
staging = main / "virtual_source_recovery_v1"
union = main / "evaluation_sources_03_union_v1"
new_eval = candidate / union.name
raw = source / "evaluate_03.sbatch"
raw_text = raw.read_text()
original_sha = "1dff1f98e42f147c0772b4e04bf275da3d6dc7234d510c80e1a3c6c01353382a"
assert sha(raw) == original_sha
anchors = {}
for i in range(3):
    folder = runtime / "main_results" / f"evaluation_sources_{i:02d}"
    summary = json.loads((folder / "summary.json").read_text())
    anchors[folder.name] = dict(summary_sha256=sha(folder / "summary.json"), trials_sha256=summary["trials_sha256"])
(root / "anchors.json").write_text(json.dumps(anchors, indent=2) + "\n")
base, original_args = raw_text.split("# Exact corrected canonical stage: evaluation_sources_03\n")
original_argv = shlex.split(original_args.splitlines()[0])
after = original_args.splitlines()[1]
new_argv = original_argv.copy()
for flag, replacement in [("--baseline", union), ("--output", new_eval)]:
    new_argv[new_argv.index(flag) + 1] = str(replacement)
new_base = base.replace("fh_stationary_evaluate_03","fh_stationary_recovery03").replace("evaluate_03_", "evaluate_union03_")
new_base = new_base.replace(str(candidate / "evaluation_sources_03"),str(new_eval))
new_base += f'test -s {shlex.quote(str(union / "source_union.json"))}\n'
native_script = new_base + shlex.join(new_argv) + "\n" + after.replace("evaluate_03_", "evaluate_union03_") + "\n"
(root / "stationary.sbatch").write_text(native_script)
merge_script = f"""#!/bin/bash
#SBATCH --job-name=fh_union_original03
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --chdir={staging}
#SBATCH --output={staging}/merge_%j.out
#SBATCH --error={staging}/merge_%j.err
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"""
merge_script += "\n".join(line for line in base.splitlines() if line.startswith(
    ("export PYTHONPATH=", "source_release=", "workspace=", "export TMPDIR=", "export TMP=", "python=", "launch=", "source_manifest=")))
merge_script += f'''
mkdir -p "$TMPDIR"
cd {staging}
sha256sum --check launch.sha256
echo "{sha(original / 'bundle.json')}  {main}/original_recovery_20261130/bundle.json" | sha256sum --check -
"$python" "$launch/verify_release.py" "$source_manifest" 8a6a791418c65e494a9c037ae49510272bcb426965eaf9102ea581da70fc7067
"$python" {staging}/merge.py {main}/original_recovery_20261130/bundle.json {staging}/anchors.json {union}
'''
(root / "merge.sbatch").write_text(merge_script)
files = ["merge.py","anchors.json","merge.sbatch","stationary.sbatch"]
(root / "launch.sha256").write_text("".join(f"{sha(root / n)}  {n}\n" for n in files))
record = dict(schema="intrmotiv/virtual-source-shard-launch/v1", original_source_recovery_job_ids=ids,
              original_recovery_bundle_sha256=sha(original / "bundle.json"),
              original_stationary_job_script_sha256=sha(raw), staging=str(staging), merged_original=str(union),
              new_candidate=str(new_eval), original_stationary_argv=original_argv, new_stationary_argv=new_argv,
              file_hashes={n:sha(root/n) for n in files+["launch.sha256"]})
(root / "launch.json").write_text(json.dumps(record, indent=2) + "\n")

"""Assemble a source-verified, CPU-only recovery analysis bundle in scratch space."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

here = Path(__file__).resolve().parent
repo = here.parents[4]
package = Path(sys.argv[1]).resolve()
package.mkdir(parents=True, exist_ok=False)
workspace = Path("/work/classic/fr_xl1014-corridor-geometry")
base = workspace / "IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127"
launch = base / "full_analysis_recovery_release_20261130"
runtime = workspace / "IntrMotiv/SF_hipposlam/runtime"
old = json.loads((here.parent/"analysis_launch/release_manifest.json").read_text())
tests = ["test_first_hit_"+name+".py" for name in ("aggregate_evaluation", "trace_analysis", "plot_evaluation", "reused_control",
         "trial_sources", "field_arrivals", "command_metrics")]
def copy(source, target):
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target)

for subdir in ("first_hit_control", "intrmotiv_study"):
    for p in (repo/"hpc_runs"/subdir).glob("*.py"):
        copy(p,package/p.relative_to(repo))
for name in tests+["test_first_hit_dmlab_evaluate.py"]:
    copy(repo/"hpc_runs"/name,package/"hpc_runs"/name)
copy(here/"run_cohort.py",package/"run_cohort.py")
copy(here.parent/"field_reuse_audit.json",package/"field_reuse_audit.json")
env = dict(launch=str(launch),workspace=str(workspace),field_npz=old["field_npz"],field_npz_sha256=old["field_npz_sha256"],
           cohort_outputs={name:str(base/directory/"full_analysis_recovery_v1") for name,directory in
                           (("original","main_r1"),("stationary","stationary_projected_r1"))})
for p in (here,package):
    (p/"environment.json").write_text(json.dumps(env,indent=2)+"\n")
for stage in ["qualification", "original", "stationary"]:
    body = f"""#!/bin/bash
#SBATCH --job-name=fh_recovery_{stage}
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --chdir={launch}
#SBATCH --output={launch}/slurm/{stage}_%j.out
#SBATCH --error={launch}/slurm/{stage}_%j.err
set -euo pipefail
: "${{SLURM_JOB_ID:?Require ordinary compute allocation}}"
export PYTHONPATH={launch}:{runtime}/torch_cuda_2_9_1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR={workspace}/tmp/fh_recovery_analysis_${{SLURM_JOB_ID}}
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
cd {launch}
sha256sum -c --quiet source.sha256
printf '%s\\n' '{old["field_npz_sha256"]}  {old["field_npz"]}' | sha256sum --check --status
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"""
    if stage=="qualification":
        body += '"$python" -m pytest -q -p no:cacheprovider ' + ' '.join('hpc_runs/'+name for name in tests) + '\n'
        for cohort in ("original","stationary"):
            body+=f'"$python" run_cohort.py {cohort} --print-only > slurm/commands_{cohort}_"$SLURM_JOB_ID".json\n'
    else:
        body+=f'"$python" run_cohort.py {stage}\n'
    body+='sha256sum -c --quiet source.sha256\n'
    for p in (here,package):
        (p/(stage+".sbatch")).write_text(body)
files = sorted(p for p in package.rglob("*") if p.is_file())
manifest = "".join(hashlib.sha256(p.read_bytes()).hexdigest()+"  "+p.relative_to(package).as_posix()+"\n" for p in files)
for p in (here,package):
    (p/"source.sha256").write_text(manifest)

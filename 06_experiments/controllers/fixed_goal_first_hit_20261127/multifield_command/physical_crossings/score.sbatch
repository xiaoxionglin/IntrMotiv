#!/bin/bash
#SBATCH --job-name=fh_physical_entry
#SBATCH --partition=cpu
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
set -euo pipefail
: "${SLURM_JOB_ID:?require allocated CPU job}"
base=$PWD
study=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
release="$study/full_analysis_recovery_release_20261130"
[[ "$base" = "$study"/physical_crossings_1130_r1 ]]
sha256sum --check --status files.sha256
(cd "$release" && sha256sum --check --status source.sha256)
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$base/tmp_$SLURM_JOB_ID" XDG_CACHE_HOME="$base/cache" MPLCONFIGDIR="$base/mpl"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
export PYTHONPATH="$release:/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/torch_cuda_2_9_1"
py=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$py" -c 'import os,pytest; import hpc_runs.first_hit_control as p; p.__path__.insert(0,os.getcwd()); raise SystemExit(pytest.main(["-q","-p","no:cacheprovider","test_first_hit_physical_crossings.py"]))'
field=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifacts"]["common_panel_fields"]["path"])' "$release/field_reuse_audit.json")
mode=$1
shift
for cohort in "$@"; do
  case "$cohort" in main_r1|stationary_projected_r1) ;; *) exit 2 ;; esac
  case "$mode" in
    partial) report="$study/partial_sources_00_11_1130/results_8963432/$cohort/report.json" ;;
    full) report="$study/$cohort/full_analysis_recovery_v1/aggregate/aggregate.json" ;;
    *) exit 2 ;;
  esac
  "$py" physical_crossings.py --report "$report" --field-audit "$release/field_reuse_audit.json" --field-npz "$field" --output "$base/$mode/$cohort"
done
sha256sum --check --status files.sha256
(cd "$release" && sha256sum --check --status source.sha256)

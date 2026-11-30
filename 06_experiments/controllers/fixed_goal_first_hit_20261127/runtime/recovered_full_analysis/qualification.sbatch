#!/bin/bash
#SBATCH --job-name=fh_recovery_qualification
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --chdir=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130
#SBATCH --output=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130/slurm/qualification_%j.out
#SBATCH --error=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130/slurm/qualification_%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Require ordinary compute allocation}"
export PYTHONPATH=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130:/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/torch_cuda_2_9_1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/fh_recovery_analysis_${SLURM_JOB_ID}
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
cd /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130
sha256sum -c --quiet source.sha256
printf '%s\n' 'a7848b1e8ed0cd526bd87c90d41f348af4008c7f1a8074a51801756df2dc3eb7  /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/cosyne27_checkpoint_20261011/common_panel/raw/COS27_C05_TEMPORAL_TEMPORAL_S99__00_COS27_C05_TEMPORAL_TEMPORAL_S99__COS27_C05_TEMPORAL_TEMPORAL__s99__f100007936/place_fields.npz' | sha256sum --check --status
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$python" -m pytest -q -p no:cacheprovider hpc_runs/test_first_hit_aggregate_evaluation.py hpc_runs/test_first_hit_trace_analysis.py hpc_runs/test_first_hit_plot_evaluation.py hpc_runs/test_first_hit_reused_control.py hpc_runs/test_first_hit_trial_sources.py hpc_runs/test_first_hit_field_arrivals.py hpc_runs/test_first_hit_command_metrics.py
"$python" run_cohort.py original --print-only > slurm/commands_original_"$SLURM_JOB_ID".json
"$python" run_cohort.py stationary --print-only > slurm/commands_stationary_"$SLURM_JOB_ID".json
sha256sum -c --quiet source.sha256

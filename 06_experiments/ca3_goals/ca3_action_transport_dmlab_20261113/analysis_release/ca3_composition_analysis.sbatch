#!/bin/bash
#SBATCH --job-name=ca3-offline-composition-analysis
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
release="$root/source_ca3_action_evaluation_20261204"
cd "$release"
test "$(git rev-parse HEAD)" = 72cbb453d14f33533d668f9a86af098e45455e7d
source /home/fr/fr_xl1014/miniforge3/etc/profile.d/conda.sh
conda activate SFgit
export PYTHONPATH="$release"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export INTRMOTIV_WORKSPACE_ROOT=/work/classic/fr_xl1014-corridor-geometry
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/composition_${SLURM_JOB_ID}
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$root/SF_hipposlam/runtime/ca3_action_transport/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export WANDB_MODE=disabled WANDB_DIR="$XDG_CACHE_HOME/wandb_runs" WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb" WANDB_DATA_DIR="$XDG_CACHE_HOME/wandb_data"
mkdir -p "$TMPDIR"
out="$root/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/composition_diagnostic_20261204"
python -m hpc_runs.ca3_action_composition_analysis \
 --study hpc_runs/studies/ca3_action_transport_80_20261113.study.json \
 --fit-dir "$out/fits" --output-dir "$out/analysis"

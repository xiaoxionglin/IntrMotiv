#!/bin/bash
#SBATCH --job-name=ca3-offline-composition-20
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
release="$root/source_ca3_composition_analysis_20261204"
cd "$release"
test "$(git rev-parse HEAD)" = b2b96040c17203676b9232d09ca9505acb893ca7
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
python -m sf_working_directories.IntrMotiv.evaluation.action_composition_probe \
 --study hpc_runs/studies/ca3_action_transport_80_20261113.study.json \
 --encoded-panel "$out/encoded_panel.npz" --output-dir "$out/fits" --run

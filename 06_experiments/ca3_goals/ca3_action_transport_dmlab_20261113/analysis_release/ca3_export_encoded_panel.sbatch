#!/bin/bash
#SBATCH --job-name=ca3-encoded-panel-export
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
set -euo pipefail
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
release="$root/source_ca3_composition_analysis_20261204"
cd "$release"
test "$(git rev-parse HEAD)" = b2b96040c17203676b9232d09ca9505acb893ca7
source /home/fr/fr_xl1014/miniforge3/etc/profile.d/conda.sh
conda activate SFgit
export PYTHONPATH="$release:$root/SF_hipposlam/runtime/controller_terminal_binding_v1"
export INTRMOTIV_WORKSPACE_ROOT=/work/classic/fr_xl1014-corridor-geometry
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MESA_SHADER_CACHE_DISABLE=true WANDB_MODE=disabled
export XDG_CACHE_HOME="$root/SF_hipposlam/runtime/ca3_action_transport/cache"
export TORCH_HOME="$root/SF_hipposlam/runtime/cache/torch"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb" WANDB_DATA_DIR="$XDG_CACHE_HOME/wandb_data" WANDB_DIR="$XDG_CACHE_HOME/wandb_runs"
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/encoded_${SLURM_JOB_ID}
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR"
python "$root/ca3_export_encoded_panel.py"

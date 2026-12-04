#!/bin/bash
#SBATCH --job-name=ca3-production-terminal-audit-v2
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
set -euo pipefail
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
release="$root/source_ca3_terminal_analysis_20261204"
cd "$release"
test "$(git rev-parse HEAD)" = 574d555dc29ec97bf87cd3061acedca3e9652946
source /home/fr/fr_xl1014/miniforge3/etc/profile.d/conda.sh
conda activate SFgit
export PYTHONPATH="$release"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export INTRMOTIV_WORKSPACE_ROOT=/work/classic/fr_xl1014-corridor-geometry
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/terminal_${SLURM_JOB_ID}
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$root/SF_hipposlam/runtime/ca3_action_transport/cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TORCH_HOME="$root/SF_hipposlam/runtime/cache/torch"
export WANDB_MODE=disabled WANDB_DIR="$XDG_CACHE_HOME/wandb_runs" WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb" WANDB_DATA_DIR="$XDG_CACHE_HOME/wandb_data"
mkdir -p "$TMPDIR"
python "$root/ca3_terminal_audit_v2.py"

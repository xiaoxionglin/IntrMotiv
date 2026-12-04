#!/bin/bash
#SBATCH --job-name=ca3-act80-common-prediction
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
set -euo pipefail
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
release="$root/source_ca3_action_evaluation_20261204"
base="$root/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113"
cd "$release"
test "$(git rev-parse HEAD)" = 7a00f7d57272a5e01a7714defa01fb36960ec522
source /home/fr/fr_xl1014/miniforge3/etc/profile.d/conda.sh
conda activate SFgit
export PYTHONPATH="$release:$root/SF_hipposlam/runtime/controller_terminal_binding_v1"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export INTRMOTIV_WORKSPACE_ROOT=/work/classic/fr_xl1014-corridor-geometry
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/ca3_common_${SLURM_JOB_ID}
export TMP="$TMPDIR" TEMP="$TMPDIR"
export MESA_SHADER_CACHE_DISABLE=true WANDB_MODE=disabled
out="$base/production_evaluation_20261204/common_prediction"
export XDG_CACHE_HOME="$out/cache" MPLCONFIGDIR="$out/cache/matplotlib"
export WANDB_DIR="$out/wandb" WANDB_CACHE_DIR="$out/cache/wandb" WANDB_DATA_DIR="$out/cache/wandb_data"
export TORCH_HOME="$root/SF_hipposlam/runtime/cache/torch"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
python "$root/ca3_common_prediction_batch.py" \
 --study "$release/hpc_runs/studies/ca3_action_transport_80_20261113.study.json" \
 --manifest "$base/terminal_audit_v2_20261204/telemetry_plan/intervention_manifest.tsv" \
 --panel "$base/qualification_mesa_20261204/field_smoke/common_panel.npz" \
 --output-dir "$out" --run

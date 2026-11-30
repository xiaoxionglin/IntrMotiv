#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Allocation required}"
base=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
analysis=$base/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
export PYTHONPATH=$analysis/action_model_native_20261130_r1:$analysis/full_analysis_recovery_release_20261130:$base/source_first_hit_control_20261127_r3:$base/SF_hipposlam/runtime/torch_cuda_2_9_1:$base/SF_hipposlam/runtime/controller_terminal_binding_v1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID MPLCONFIGDIR=$PWD/matplotlib XDG_CACHE_HOME=$PWD/cache
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
sha256sum --quiet -c files.sha256
p=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
if [[ "$1" == pilot ]]; then
    "$p" -m unittest test_metrics_v2
fi
exec "$p" advance.py "$1" "$2"

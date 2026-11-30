#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Allocation required}"
space=/work/classic/fr_xl1014-corridor-geometry
base=$space/IntrMotiv
runtime=$base/SF_hipposlam/runtime
export INTRMOTIV_WORKSPACE_ROOT=$space INTRMOTIV_RUNTIME_SOURCE=$base/source_first_hit_control_20261127_r3
export PYTHONPATH=$INTRMOTIV_RUNTIME_SOURCE:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled TORCH_HOME=$runtime/cache/torch
export TMPDIR=$space/tmp/stud_$SLURM_JOB_ID
export TMP=$TMPDIR TEMP=$TMPDIR XDG_CACHE_HOME=$PWD/cache MPLCONFIGDIR=$PWD/matplotlib
export DMLAB_CACHE_DIR=$PWD/dmlab_cache WANDB_DIR=$PWD/wandb WANDB_DATA_DIR=$PWD/wandb_data WANDB_CACHE_DIR=$PWD/wandb_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
[[ "$PWD" == "$space"/* ]]
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$DMLAB_CACHE_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
if [[ "$1" == score ]]; then
    /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python -m unittest test_student_pilot
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score.py
fi
exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python worker.py "$1"

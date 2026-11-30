#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires a separate native allocation}"
workspace=/work/classic/fr_xl1014-corridor-geometry
project=$workspace/IntrMotiv
runtime=$project/SF_hipposlam/runtime
study=$project/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
[[ "$PWD" == "$study/historical_dg11_primitive_20261130_r1" ]]
export PATH=$study/native_runtime_scipy_20261130_r1/bin:$PATH
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export INTRMOTIV_WORKSPACE_ROOT=$workspace INTRMOTIV_RUNTIME_SOURCE=$project/source_first_hit_control_20261127_r3
export PYTHONPATH=$INTRMOTIV_RUNTIME_SOURCE:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export TORCH_HOME=$runtime/cache/torch PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID XDG_CACHE_HOME=$PWD/cache MPLCONFIGDIR=$PWD/matplotlib
export DMLAB_CACHE_DIR=$PWD/dmlab_cache WANDB_DIR=$PWD/wandb WANDB_DATA_DIR=$PWD/wandb_data WANDB_CACHE_DIR=$PWD/wandb_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$DMLAB_CACHE_DIR" "$WANDB_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
sha256sum --quiet -c files.sha256
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$python" -m pytest -q -p no:cacheprovider test_branch_worker.py
exec "$python" worker.py --run

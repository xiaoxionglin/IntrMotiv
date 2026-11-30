#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?Native evaluation requires Slurm}"
workspace=/work/classic/fr_xl1014-corridor-geometry
project=$workspace/IntrMotiv
source_release=$project/source_first_hit_control_20261127_r3
runtime=$project/SF_hipposlam/runtime
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
export INTRMOTIV_WORKSPACE_ROOT=$workspace INTRMOTIV_RUNTIME_SOURCE=$source_release
export PYTHONPATH=$source_release:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export TORCH_HOME=$runtime/cache/torch PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID XDG_CACHE_HOME=$PWD/cache MPLCONFIGDIR=$PWD/matplotlib
export DMLAB_CACHE_DIR=$PWD/dmlab_cache WANDB_DIR=$PWD/wandb WANDB_DATA_DIR=$PWD/wandb_data WANDB_CACHE_DIR=$PWD/wandb_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
[[ "$PWD" == "$workspace"/* ]]
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$DMLAB_CACHE_DIR" "$WANDB_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
sha256sum --quiet -c files.sha256
if [[ "$1" == discover ]]; then
    "$python" -c 'import sys, pytest, hpc_runs.first_hit_control as p; p.__path__.insert(0, "overlay"); sys.exit(pytest.main(["-q","test_randomized_action_adapter.py","-p","no:cacheprovider"]))'
fi
exec "$python" worker.py "$@"

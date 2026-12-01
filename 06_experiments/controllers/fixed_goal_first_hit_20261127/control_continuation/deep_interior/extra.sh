#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires allocated native execution}"
project=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
study=$project/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
runtime=$project/SF_hipposlam/runtime
[[ "$PWD" == "$study"/deep_interior_extra_20261201_r1 ]]
export INTRMOTIV_WORKSPACE_ROOT=/work/classic/fr_xl1014-corridor-geometry
export INTRMOTIV_RUNTIME_SOURCE=$project/source_first_hit_control_20261127_r3
export PYTHONPATH=$INTRMOTIV_RUNTIME_SOURCE:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export PATH=$study/native_runtime_scipy_20261130_r1/bin:$PATH
export TORCH_HOME=$runtime/cache/torch PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID XDG_CACHE_HOME=$PWD/cache MPLCONFIGDIR=$PWD/matplotlib
export DMLAB_CACHE_DIR=$PWD/dmlab_cache WANDB_DIR=$PWD/wandb WANDB_DATA_DIR=$PWD/wandb_data WANDB_CACHE_DIR=$PWD/wandb_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$DMLAB_CACHE_DIR" "$WANDB_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
sha256sum --quiet -c release.sha256
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
if [[ "$1" == verify ]]; then
    export PYTHONPATH=$PWD:$study/full_analysis_recovery_release_20261130:$PYTHONPATH
    "$python" -c 'import sys,runpy,hpc_runs.first_hit_control as p; p.__path__[:0]=[sys.path[0] or ".",sys.argv.pop(1)]; runpy.run_path("extra_verify.py",run_name="__main__")' "$study/physical_crossings_1130_r1" | gzip -n > "extra.$SLURM_JOB_ID.tmp"
    mv "extra.$SLURM_JOB_ID.tmp" native.complete.json.gz
else
    exec "$python" extra_worker.py "$@"
fi

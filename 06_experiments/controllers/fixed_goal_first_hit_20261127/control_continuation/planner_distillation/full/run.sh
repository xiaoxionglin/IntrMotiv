#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Allocation required}"
space=/work/classic/fr_xl1014-corridor-geometry
base=$space/IntrMotiv
runtime=$base/SF_hipposlam/runtime
study=$base/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
[[ "$PWD" == "$study/action_model_distilled_full_20261130_r1" ]]
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled TORCH_HOME=$runtime/cache/torch
export INTRMOTIV_WORKSPACE_ROOT=$space INTRMOTIV_RUNTIME_SOURCE=$base/source_first_hit_control_20261127_r3
export PYTHONPATH=$INTRMOTIV_RUNTIME_SOURCE:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID XDG_CACHE_HOME=$PWD/cache MPLCONFIGDIR=$PWD/matplotlib
export DMLAB_CACHE_DIR=$PWD/dmlab_cache WANDB_DIR=$PWD/wandb WANDB_DATA_DIR=$PWD/wandb_data WANDB_CACHE_DIR=$PWD/wandb_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$DMLAB_CACHE_DIR" "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR"
sha256sum --quiet -c files.sha256
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
if [[ "$1" == decide ]]; then
    exec "$python" registration.py --decide
fi
if [[ "$1" == schedule ]]; then
    shift
    exec "$python" schedule.py "$@"
fi
if [[ "$1" == score ]]; then
    export PYTHONPATH=$study/full_analysis_recovery_release_20261130:$PYTHONPATH
    export CROSSINGS=$study/physical_crossings_1130_r1
    (cd "$study/full_analysis_recovery_release_20261130" && sha256sum --quiet -c source.sha256)
    (cd "$CROSSINGS" && sha256sum --quiet -c files.sha256)
    shift
    exec "$python" -c 'import os,runpy,sys,hpc_runs.first_hit_control as p; p.__path__[:0]=[os.path.join(os.getcwd(),"overlay"),os.environ["CROSSINGS"]];sys.argv=["score_full.py",*sys.argv[1:]];runpy.run_path("score_full.py",run_name="__main__")' "$@"
fi
[[ "$1" == run ]]
shift
exec "$python" worker.py "$@"

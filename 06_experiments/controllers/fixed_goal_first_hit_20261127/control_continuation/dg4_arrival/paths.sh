#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
study=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
[[ "$PWD" == "$study/dg4_arrival_20261201_r1" ]]
base=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
runtime=$base/SF_hipposlam/runtime
export PYTHONPATH=$study/full_analysis_recovery_release_20261130:$base/source_first_hit_control_20261127_r3:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
sha256sum --quiet -c path_analysis.sha256
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$python" -c 'import sys,runpy,hpc_runs.first_hit_control as p; p.__path__.insert(0,sys.argv.pop(1)); runpy.run_path("paths.py",run_name="__main__")' "$study/physical_crossings_1130_r1" "$1" | gzip > "paths_$1.tmp"
mv "paths_$1.tmp" "paths_$1.json.gz"

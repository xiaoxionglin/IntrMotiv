#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires a CPU allocation}"
base=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
runtime=$base/SF_hipposlam/runtime
study=$base/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
[[ "$PWD" == "$study/independent_planner_64_20261130_r1" ]]
export PYTHONPATH=$study/full_analysis_recovery_release_20261130:$base/source_first_hit_control_20261127_r3:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"
sha256sum --quiet -c analysis.sha256
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$python" score.py . > order.tmp
mv order.tmp order.json
"$python" -c 'import sys,runpy,hpc_runs.first_hit_control as p; p.__path__.insert(0,sys.argv[1]); runpy.run_path("fields.py",run_name="__main__")' "$study/physical_crossings_1130_r1" > fields.tmp
mv fields.tmp fields.json

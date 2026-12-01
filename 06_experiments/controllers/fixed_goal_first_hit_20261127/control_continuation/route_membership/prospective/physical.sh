#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires allocation}"
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
study=$root/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
[[ "$PWD" == "$study/membership_prospective_dg4_20261201_r1" ]]
runtime=$root/SF_hipposlam/runtime
export PYTHONPATH=$PWD:$study/full_analysis_recovery_release_20261130:$root/source_first_hit_control_20261127_r3:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
sha256sum --quiet -c release.sha256
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$python" -c 'import sys,runpy,hpc_runs.first_hit_control as p; p.__path__[:0]=[sys.path[0] or ".",sys.argv.pop(1)]; runpy.run_path("verify.py",run_name="__main__")' "$study/physical_crossings_1130_r1" | gzip -n > "native.$SLURM_JOB_ID.tmp"
ln "native.$SLURM_JOB_ID.tmp" native.complete.json.gz
unlink "native.$SLURM_JOB_ID.tmp"

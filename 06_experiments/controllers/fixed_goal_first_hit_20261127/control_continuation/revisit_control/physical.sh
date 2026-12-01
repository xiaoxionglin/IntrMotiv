#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires allocation}"
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
study=$root/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
[[ "$PWD" == "$study/route_membership_fresh_20261201_r1" || "$PWD" == "$study/route_membership_20261201_r1" || "$PWD" == "$study/route_context_20261201_r1" || "$PWD" == "$study/route_context_fresh_20261201_r1" || "$PWD" == "$study/visual_routes_20261201_r1" || "$PWD" == "$study/visual_routes_fresh_20261201_r1" || "$PWD" == "$study/revisit_control_20261201_r1" || "$PWD" == "$study/sensory_readout_20261201_r1" || "$PWD" == "$study/anchor_routes_20261201_r1" || "$PWD" == "$study/competing_outcomes_20261201_r1" || "$PWD" == "$study/ordered_routes_20261201_r1" || "$PWD" == "$study/ordered_transfer_20261201_r1" || "$PWD" == "$study/route_failure_20261201_r1" || "$PWD" == "$study/bank_transfer_20261201_r1" || "$PWD" == "$study/bank_replication_20261201_r1" || "$PWD" == "$study/route_failure_replication_20261201_r1" ]]
runtime=$root/SF_hipposlam/runtime
export PYTHONPATH=$PWD:$study/full_analysis_recovery_release_20261130:$root/source_first_hit_control_20261127_r3:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
sha256sum --quiet -c analysis.sha256
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$python" -c 'import sys,runpy,hpc_runs.first_hit_control as p; p.__path__.insert(0,sys.argv.pop(1)); runpy.run_path("collect.py",run_name="__main__")' "$study/physical_crossings_1130_r1" "$study" "$1" --physical | gzip -n > "$1.$SLURM_JOB_ID.tmp"
mv "$1.$SLURM_JOB_ID.tmp" "$1.complete.json.gz"

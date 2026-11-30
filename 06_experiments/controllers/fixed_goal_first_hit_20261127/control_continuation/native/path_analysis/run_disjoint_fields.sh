#!/usr/bin/env bash
set -eu
: "${SLURM_JOB_ID:?requires an allocated CPU}"
workspace=/work/classic/fr_xl1014-corridor-geometry
project=$workspace/IntrMotiv
runtime=$project/SF_hipposlam/runtime
study=$project/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
[[ "$PWD" == "$study/command_disjoint_fields_20261130_r1" ]]
readers=$study/command_paths_20261130_r1
canonical=$study/full_analysis_recovery_release_20261130
crossings=$study/physical_crossings_1130_r1
student=$study/action_model_distilled_full_20261130_r1
export PYTHONPATH=$readers:$canonical:$project/source_first_hit_control_20261127_r3:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID XDG_CACHE_HOME=$PWD/cache
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
sha256sum --quiet -c files.sha256
(cd "$readers" && sha256sum --quiet -c files.sha256)
(cd "$canonical" && sha256sum --quiet -c source.sha256)
(cd "$crossings" && sha256sum --quiet -c files.sha256)
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
audit=$canonical/field_reuse_audit.json
atlas=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifacts"]["common_panel_fields"]["path"])' "$audit")
exec "$python" -c 'import runpy,sys,hpc_runs.first_hit_control as p; p.__path__.insert(0,sys.argv.pop(1));runpy.run_path("disjoint_fields.py",run_name="__main__")' "$crossings" \
    --base "$study" --module "$student/physical.py" --audit "$audit" --atlas "$atlas" --output "$PWD/seed_disjoint.json"

#!/usr/bin/env bash
set -eu
: "${SLURM_JOB_ID:?run the numerical analysis inside its CPU allocation}"
workspace=/work/classic/fr_xl1014-corridor-geometry
base=$workspace/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
[[ "$PWD" == "$base/command_paths_20261130_r1" ]]
[[ "$1" == table || "$1" == student ]]
[[ "$2" == original || "$2" == fresh ]]
phase=full
family=$1
cohort=$2
source_root=$base/full_analysis_recovery_release_20261130
crossings=$base/physical_crossings_1130_r1
runtime=$workspace/IntrMotiv/SF_hipposlam/runtime
export PYTHONPATH=$source_root:$workspace/IntrMotiv/source_first_hit_control_20261127_r3:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export PYTHONUSERBASE=$base/native_runtime_scipy_20261130_r1/userbase
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID XDG_CACHE_HOME=$PWD/cache
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
sha256sum --quiet -c files.sha256
(cd "$source_root" && sha256sum --quiet -c source.sha256)
(cd "$crossings" && sha256sum --quiet -c files.sha256)
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
audit=$source_root/field_reuse_audit.json
atlas=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["artifacts"]["common_panel_fields"]["path"])' "$audit")
"$python" -c 'import pytest,sys,hpc_runs.first_hit_control as p; p.__path__.insert(0,sys.argv[1]); raise SystemExit(pytest.main(["-q","-p","no:cacheprovider","test_paths.py"]))' "$crossings"
exec "$python" -c 'import runpy,sys,hpc_runs.first_hit_control as p; p.__path__.insert(0,sys.argv.pop(1));runpy.run_path("analyze.py",run_name="__main__")' "$crossings" \
    --base "$base" --audit "$audit" --atlas "$atlas" --phase "$phase" --family "$family" --cohort "$cohort" --output "$PWD/${family}_${cohort}_${phase}"

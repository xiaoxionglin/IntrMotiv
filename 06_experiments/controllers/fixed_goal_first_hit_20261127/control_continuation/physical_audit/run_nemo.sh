#!/usr/bin/env bash
# Run from a separate workspace analysis directory containing the scorer and test.
#SBATCH --job-name=dg_physical_command
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
set -euo pipefail
: "${SLURM_JOB_ID:?use a CPU analysis allocation}"
workspace=/work/classic/fr_xl1014-corridor-geometry
runtime="$workspace/IntrMotiv/SF_hipposlam/runtime"
study="$workspace/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127"
canonical="$study/full_analysis_recovery_release_20261130"
crossings="$study/physical_crossings_1130_r1"
analysis_root=$PWD
test "$#" -eq 3
cohort=$1
phase=$2
packets=$(realpath "$3")
[[ $(realpath "$analysis_root") == "$study"/* && "$packets" == "$study"/* ]]
[[ "$cohort" == fresh || "$cohort" == original ]]
[[ "$phase" == pilot || "$phase" == full ]]
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$canonical:$workspace/IntrMotiv/source_first_hit_control_20261127_r3:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1"
export TMPDIR="$analysis_root/tmp/${SLURM_JOB_ID}" XDG_CACHE_HOME="$analysis_root/cache" MPLCONFIGDIR="$analysis_root/mpl"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
sha256sum --quiet -c files.sha256
(cd "$canonical" && sha256sum --quiet -c source.sha256)
(cd "$crossings" && sha256sum --quiet -c files.sha256)
audit="$canonical/field_reuse_audit.json"
atlas=$("$python" -c 'import json, sys; print(json.load(open(sys.argv[1]))["artifacts"]["common_panel_fields"]["path"])' "$audit")
# The earlier crossing scorer lived in a separate release containing only that extension.
export INTRMOTIV_AUDITED_CROSSINGS="$crossings"
"$python" -c 'import os, pytest, hpc_runs.first_hit_control as p; p.__path__.insert(0,os.environ["INTRMOTIV_AUDITED_CROSSINGS"]); raise SystemExit(pytest.main(["-q","-p","no:cacheprovider","test_score.py"]))'
"$python" -c 'import os, runpy, hpc_runs.first_hit_control as p; p.__path__.insert(0,os.environ["INTRMOTIV_AUDITED_CROSSINGS"]); runpy.run_path("score.py",run_name="__main__")' \
    --root "$packets" --field-audit "$audit" --field-npz "$atlas" --cohort "$cohort" --phase "$phase" \
    --output "$analysis_root/${cohort}_${phase}_${SLURM_JOB_ID}.json"
sha256sum --quiet -c files.sha256

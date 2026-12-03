#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated DMLab job}"
seed=$1
sha256sum --quiet -c dg2_fresh_localization/release.sha256
bash event_localization_native_r1/pose_belief.sh --event-localization 2 "$seed"
study=$(dirname "$PWD")
export PYTHONPATH=$PWD:$PWD/endpoint_prospective_panel
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
result=dg2_fresh_localization/$seed
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python dg2_fresh_localization/score_event_localization.py \
    "$PWD" 2 "$seed" > "$result.$SLURM_JOB_ID.tmp"
mv "$result.$SLURM_JOB_ID.tmp" "$result.json"

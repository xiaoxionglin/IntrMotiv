#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated DMLab job}"
goal=$1
seed=$2
sha256sum --quiet -c retry_risk_native_r1.sha256
bash retry_risk_native_r1/pose_belief.sh --retry-risk "$goal" "$seed"
study=$(dirname "$PWD")
export PYTHONPATH=$PWD PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
result=retry_risk_pilot_${goal}_${seed}
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python retry_risk_native_r1/score_early_belief.py \
    "$PWD" "$goal" "$seed" --variant retry_risk > "$result.$SLURM_JOB_ID.tmp"
mv "$result.$SLURM_JOB_ID.tmp" "$result.json"

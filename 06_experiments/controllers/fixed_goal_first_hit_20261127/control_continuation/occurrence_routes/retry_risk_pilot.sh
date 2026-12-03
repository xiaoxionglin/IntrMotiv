#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated DMLab job}"
goal=$1
seed=$2
variant=${3:-retry_risk}
case "$variant" in
    retry_risk|arrival_slack|arrival_events|event_localization|heading_support) ;;
    *) exit 2 ;;
esac
release=${variant}_native_r1
sha256sum --quiet -c "$release.sha256"
bash "$release/pose_belief.sh" "--${variant//_/-}" "$goal" "$seed"
study=$(dirname "$PWD")
export PYTHONPATH=$PWD PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
result=${variant}_pilot_${goal}_${seed}
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python "$release/score_early_belief.py" \
    "$PWD" "$goal" "$seed" --variant "$variant" > "$result.$SLURM_JOB_ID.tmp"
mv "$result.$SLURM_JOB_ID.tmp" "$result.json"

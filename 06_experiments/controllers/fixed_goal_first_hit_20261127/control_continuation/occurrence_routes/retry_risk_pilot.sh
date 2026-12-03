#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated DMLab job}"
goal=$1
seed=$2
variant=${3:-retry_risk}
case "$variant" in
    retry_risk|arrival_slack|arrival_events|event_localization|heading_support|endpoint_prospective|tight_endpoint|endpoint_memory|endpoint_memory_split) ;;
    *) exit 2 ;;
esac
release=${variant}_native_r1
sha256sum --quiet -c "$release.sha256"
bash "$release/pose_belief.sh" "--${variant//_/-}" "$goal" "$seed"
study=$(dirname "$PWD")
export PYTHONPATH=$PWD PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
result=${variant}_pilot_${goal}_${seed}
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
if [[ "$variant" == endpoint_prospective ]]; then
    "$python" "$release/score_endpoint_prospective.py" "$PWD" "$goal" "$seed" > "$result.$SLURM_JOB_ID.tmp"
elif [[ "$variant" == endpoint_memory_split ]]; then
    "$python" "$release/score_endpoint_memory_split.py" "$PWD" "$goal" "$seed" > "$result.$SLURM_JOB_ID.tmp"
elif [[ "$variant" == endpoint_memory ]]; then
    "$python" "$release/score_endpoint_memory.py" "$PWD" "$goal" "$seed" > "$result.$SLURM_JOB_ID.tmp"
else
    "$python" "$release/score_early_belief.py" "$PWD" "$goal" "$seed" --variant "$variant" > "$result.$SLURM_JOB_ID.tmp"
fi
mv "$result.$SLURM_JOB_ID.tmp" "$result.json"

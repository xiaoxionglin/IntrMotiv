#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c score_policy_collection.sha256
out=policy_collection
if [[ "${1:-}" == --pilot ]]; then
    out=policy_collection_gate
fi
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_policy_collection.py "$PWD" "$@" > "$out.$SLURM_JOB_ID.tmp"
mv "$out.$SLURM_JOB_ID.tmp" "$out.json"

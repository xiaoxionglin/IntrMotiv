#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
sha256sum --quiet -c score_endpoint_replay.sha256
study=$(dirname "$PWD")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
out=endpoint_replay
if [[ "${1:-}" == --pilot ]]; then
    out=endpoint_replay_gate
fi
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_endpoint_replay.py "$PWD" "$@" > "$out.$SLURM_JOB_ID.tmp"
mv "$out.$SLURM_JOB_ID.tmp" "$out.json"

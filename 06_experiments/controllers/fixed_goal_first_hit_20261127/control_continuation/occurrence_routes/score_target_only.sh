#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
study=$(dirname "$(dirname "$PWD")")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c release.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_target_only.py "$PWD/.." \
    > "target_only.$SLURM_JOB_ID.tmp"
mv "target_only.$SLURM_JOB_ID.tmp" target_only.json

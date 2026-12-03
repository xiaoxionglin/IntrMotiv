#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c archived_rectified.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python archived_rectified.py \
    "$study/prospective_uniform_20261201_r1" uniform_native.json > "archived_rectified.$SLURM_JOB_ID.tmp"
mv "archived_rectified.$SLURM_JOB_ID.tmp" archived_rectified.json

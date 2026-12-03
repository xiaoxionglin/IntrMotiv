#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c pose_support.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python pose_support.py "$PWD" > "pose_support.$SLURM_JOB_ID.tmp"
mv "pose_support.$SLURM_JOB_ID.tmp" pose_support.json

#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c score_route_order.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_route_order.py "$PWD" all \
    847000 847001 847002 847003 > "steering_order.$SLURM_JOB_ID.tmp"
mv "steering_order.$SLURM_JOB_ID.tmp" steering_order.json

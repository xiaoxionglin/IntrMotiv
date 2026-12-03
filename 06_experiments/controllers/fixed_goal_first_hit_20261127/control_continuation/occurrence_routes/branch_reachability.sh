#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c branch_reachability.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python branch_reachability.py "$PWD" > "branch_reachability.$SLURM_JOB_ID.tmp"
mv "branch_reachability.$SLURM_JOB_ID.tmp" branch_reachability.json

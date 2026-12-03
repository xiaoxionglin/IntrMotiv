#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
sha256sum --quiet -c release.sha256
study=$(dirname "$(dirname "$PWD")")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase PYTHONPATH=$PWD/..
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_endpoint_precision.py "$PWD/.." > "endpoint_precision.$SLURM_JOB_ID.tmp"
mv "endpoint_precision.$SLURM_JOB_ID.tmp" endpoint_precision.json

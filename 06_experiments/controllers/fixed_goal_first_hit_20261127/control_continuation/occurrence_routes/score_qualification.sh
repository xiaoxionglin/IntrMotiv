#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c qualification_analysis.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_execution_qualification.py "$PWD" --seed-count 4 > "qualification.$SLURM_JOB_ID.tmp"
mv "qualification.$SLURM_JOB_ID.tmp" qualification_results.json

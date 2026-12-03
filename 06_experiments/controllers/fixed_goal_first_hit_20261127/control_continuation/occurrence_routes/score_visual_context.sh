#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c score_visual_context.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python context_analysis/score_visual_context.py "$PWD" > "visual_context.$SLURM_JOB_ID.tmp"
mv "visual_context.$SLURM_JOB_ID.tmp" visual_context.json

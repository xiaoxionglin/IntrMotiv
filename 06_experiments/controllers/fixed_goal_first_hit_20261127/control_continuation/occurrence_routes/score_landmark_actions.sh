#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c score_landmark_actions.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python actions_analysis/score_landmark_actions.py "$PWD" > "landmark_actions.$SLURM_JOB_ID.tmp"
mv "landmark_actions.$SLURM_JOB_ID.tmp" landmark_actions.json

#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c score_pose_belief.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_pose_belief.py "$PWD" > "pose_belief.$SLURM_JOB_ID.tmp"
mv "pose_belief.$SLURM_JOB_ID.tmp" pose_belief.json

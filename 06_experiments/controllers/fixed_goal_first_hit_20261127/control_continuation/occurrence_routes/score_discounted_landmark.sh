#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c score_discounted_landmark.sha256
python_bin=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
for study in bridge actions; do
    "$python_bin" "discounted_analysis/score_landmark_$study.py" "$PWD" --discount .97 > "discounted_$study.$SLURM_JOB_ID.tmp"
    mv "discounted_$study.$SLURM_JOB_ID.tmp" "discounted_$study.json"
done

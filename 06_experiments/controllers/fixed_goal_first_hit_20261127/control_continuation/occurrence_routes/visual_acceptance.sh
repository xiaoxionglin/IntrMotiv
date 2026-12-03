#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c visual_acceptance.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python visual_acceptance.py "$PWD" \
    "$study/occurrence_bank_20261203_r1/physical_panel.json" > "visual_acceptance.$SLURM_JOB_ID.tmp"
mv "visual_acceptance.$SLURM_JOB_ID.tmp" visual_acceptance.json

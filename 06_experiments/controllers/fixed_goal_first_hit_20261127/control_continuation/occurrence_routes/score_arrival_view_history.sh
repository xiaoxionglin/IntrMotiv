#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
sha256sum --quiet -c release.sha256
study=$(dirname "$(dirname "$PWD")")
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_arrival_view_history.py "$PWD/.." \
    "$study/occurrence_bank_20261203_r1/physical_panel.json" > "arrival_view_history.$SLURM_JOB_ID.tmp"
mv "arrival_view_history.$SLURM_JOB_ID.tmp" arrival_view_history.json

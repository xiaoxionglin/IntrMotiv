#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
study=$(dirname "$(dirname "$PWD")")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c release.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_visual_embedding.py "$PWD/.." --actions \
    "$study/occurrence_bank_20261203_r1/physical_panel.json" \
    "$study/membership_prospective_all_20261201_r1/corrected.npz" > "actions.$SLURM_JOB_ID.tmp"
mv "actions.$SLURM_JOB_ID.tmp" actions.json

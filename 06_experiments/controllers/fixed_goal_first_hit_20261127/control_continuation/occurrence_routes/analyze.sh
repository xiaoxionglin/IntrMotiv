#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
python_bin=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
sha256sum --quiet -c analysis.sha256
"$python_bin" score.py "$PWD" > "scores.$SLURM_JOB_ID.tmp"
"$python_bin" panel.py "$PWD" > "panel.$SLURM_JOB_ID.tmp"
mv "scores.$SLURM_JOB_ID.tmp" scores.json
mv "panel.$SLURM_JOB_ID.tmp" physical_panel.json

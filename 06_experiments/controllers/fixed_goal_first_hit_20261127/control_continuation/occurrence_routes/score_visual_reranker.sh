#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
study=$(dirname "$(dirname "$PWD")")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c release.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python score_visual_reranker.py "$PWD/.." \
    "reranker.$SLURM_JOB_ID.npz" > "reranker.$SLURM_JOB_ID.tmp"
mv "reranker.$SLURM_JOB_ID.npz" reranker_weights.npz
mv "reranker.$SLURM_JOB_ID.tmp" reranker.json

#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis job}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=4
study=$(dirname "$PWD")
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
sha256sum --quiet -c score_visual_graph.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python graph_analysis/score_visual_graph.py "$PWD" \
    "$study/occurrence_bank_20261203_r1/physical_panel.json" > "visual_graph.$SLURM_JOB_ID.tmp"
mv "visual_graph.$SLURM_JOB_ID.tmp" visual_graph.json

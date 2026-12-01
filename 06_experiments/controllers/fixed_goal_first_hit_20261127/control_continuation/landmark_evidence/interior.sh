#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires allocation}"
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
[[ "$PWD" == "$root/interior_index_20261201_r1" ]]
export PYTHONUSERBASE=$root/native_runtime_scipy_20261130_r1/userbase
export TMPDIR=$PWD/tmp PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR"
sha256sum --quiet -c release.sha256
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python interior.py "$root/landmark_evidence_20261201_r1" | gzip -n > "score.$SLURM_JOB_ID.tmp"
mv "score.$SLURM_JOB_ID.tmp" score.json.gz

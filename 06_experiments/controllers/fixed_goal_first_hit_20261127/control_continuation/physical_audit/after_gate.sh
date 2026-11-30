#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Require allocation}"
[[ "$PWD" == /work/classic/fr_xl1014-corridor-geometry/* ]]
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
sha256sum --quiet -c files.sha256
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$python" schedule.py expand
exec "$python" schedule.py expand --submit

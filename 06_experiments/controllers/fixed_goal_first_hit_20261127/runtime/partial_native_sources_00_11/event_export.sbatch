#!/bin/bash
#SBATCH --job-name=fh_partial_events
#SBATCH --partition=cpu
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
set -euo pipefail
base=$PWD
[[ $base = /work/classic/fr_xl1014-corridor-geometry/* ]]
: "${SLURM_JOB_ID:?}"
sha256sum --check --status code.sha256
sha256sum --check --status events.sha256
export TMPDIR="$base/tmp_$SLURM_JOB_ID" XDG_CACHE_HOME="$base/cache" MPLCONFIGDIR="$base/mpl"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$base:/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_first_hit_stationary_20261127_r1:/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/torch_cuda_2_9_1"
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$python" event_export.py results_8963432
sha256sum --check --status code.sha256
sha256sum --check --status events.sha256

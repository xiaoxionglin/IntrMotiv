#!/bin/bash
#SBATCH --job-name=fh_winner_panel
#SBATCH --partition=cpu
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
set -euo pipefail
base=$PWD
[[ $base = /work/classic/fr_xl1014-corridor-geometry/* ]]
: "${SLURM_JOB_ID:?}"
sha256sum --check --status replay.sha256
workspace=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
source="$workspace/source_first_hit_control_20261127_r3"
runtime="$workspace/SF_hipposlam/runtime"
export TMPDIR="$base/tmp_$SLURM_JOB_ID" XDG_CACHE_HOME="$base/cache" MPLCONFIGDIR="$base/mpl"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$source:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1"
export TORCH_HOME="$runtime/cache/torch"
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
"$python" replay.py "results_$SLURM_JOB_ID"
sha256sum --check --status replay.sha256

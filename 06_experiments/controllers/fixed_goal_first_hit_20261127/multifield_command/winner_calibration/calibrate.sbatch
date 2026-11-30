#!/bin/bash
#SBATCH --job-name=fh_winner_atlas
#SBATCH --partition=cpu
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
set -euo pipefail
[[ $PWD = /work/classic/fr_xl1014-corridor-geometry/* ]]
: "${SLURM_JOB_ID:?}" "${1:?verified replay result directory required}"
sha256sum --check --status calibrate.sha256
workspace=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
export PYTHONPATH="$workspace/source_first_hit_control_20261127_r3:$workspace/SF_hipposlam/runtime/torch_cuda_2_9_1"
export TMPDIR="$PWD/tmp_$SLURM_JOB_ID" XDG_CACHE_HOME="$PWD/cache" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python calibrate.py "$1" "results_$SLURM_JOB_ID"
sha256sum --check --status calibrate.sha256

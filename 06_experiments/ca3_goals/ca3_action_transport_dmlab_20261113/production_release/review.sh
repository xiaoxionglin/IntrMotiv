#!/bin/bash
set -euo pipefail
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
release="$root/source_ca3_action_transport_20261113"
cd "$release"
test "$(git rev-parse HEAD)" = 9325eb3c2dfe489bafd1df9e132576ef73904855
test -z "$(git status --porcelain --untracked-files=no)"
test "$(sha256sum "$root/ca3_action_production_release.bundle" | cut -d' ' -f1)" = 55ae187e72703a982343e7e1722cd75065baf6ff97311910b2ae2c00a8696303
git bundle verify "$root/ca3_action_production_release.bundle"
git fetch "$root/ca3_action_production_release.bundle" HEAD
git merge --ff-only FETCH_HEAD
source /home/fr/fr_xl1014/miniforge3/etc/profile.d/conda.sh
conda activate SFgit
export PYTHONPATH="$release:$root/SF_hipposlam/runtime/controller_terminal_binding_v1"
export INTRMOTIV_WORKSPACE_ROOT=/work/classic/fr_xl1014-corridor-geometry
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MESA_SHADER_CACHE_DISABLE=true
export XDG_CACHE_HOME="$root/SF_hipposlam/runtime/ca3_action_transport/cache"
export TORCH_HOME="$root/SF_hipposlam/runtime/cache/torch"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb" WANDB_DATA_DIR="$XDG_CACHE_HOME/wandb_data" WANDB_DIR="$XDG_CACHE_HOME/wandb_runs"
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/ca3_release_review
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR" "$MPLCONFIGDIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_DIR"
python "$root/ca3_production_prepare.py" --study-sha 337e1f96d640092920e6c15be41892fdb795edefc7f10f16e05d19f974230571 --runtime-commit 998bdcee482f4f2d899a95a02f6ae7c0dc93869c

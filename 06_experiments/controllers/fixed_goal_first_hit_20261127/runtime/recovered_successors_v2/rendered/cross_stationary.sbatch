#!/bin/bash
#SBATCH --job-name=fh_v2_cross_stationary
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --chdir=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/complete_panel_recovery_v2
#SBATCH --output=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/complete_panel_recovery_v2/slurm/cross_stationary_%j.out
#SBATCH --error=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/complete_panel_recovery_v2/slurm/cross_stationary_%j.err
set -euo pipefail
: "${SLURM_JOB_ID:?Require ordinary compute allocation}"
export PYTHONPATH=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130:/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/torch_cuda_2_9_1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/fh_recovery_analysis_${SLURM_JOB_ID}
export TMP="$TMPDIR" TEMP="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" MPLCONFIGDIR="$TMPDIR/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
cd /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/complete_panel_recovery_v2
sha256sum -c --quiet source.sha256
printf '%s\n' 'a7848b1e8ed0cd526bd87c90d41f348af4008c7f1a8074a51801756df2dc3eb7  /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/cosyne27_checkpoint_20261011/common_panel/raw/COS27_C05_TEMPORAL_TEMPORAL_S99__00_COS27_C05_TEMPORAL_TEMPORAL_S99__COS27_C05_TEMPORAL_TEMPORAL__s99__f100007936/place_fields.npz' | sha256sum --check --status
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
echo "a5bfd9434016cf13667f4c1772ff4c7180dbc8c4002ee17c1d705841f658fefa  /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130/source.sha256" | sha256sum --check --status
(cd /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130 && sha256sum --check --quiet source.sha256)
echo "983239874d77e7ae693fe872ce47614603828af53112293471a64145c6d4422b  /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/physical_crossings_1130_r1/files.sha256" | sha256sum --check --status
(cd /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/physical_crossings_1130_r1 && sha256sum --check --quiet files.sha256)
echo "671dd35f6bc96343d30bb6b79d455fc08dd0d058f01c5cebef209a668089b2cf  /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/main_r1/virtual_source_recovery_v1/launch.sha256" | sha256sum --check --status
(cd /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/main_r1/virtual_source_recovery_v1 && sha256sum --check --quiet launch.sha256)
mkdir -p /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/complete_panel_recovery_v2/physical
"$python" /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/physical_crossings_1130_r1/physical_crossings.py --report /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/stationary_projected_r1/full_analysis_recovery_v2/aggregate/aggregate.json --field-audit /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/full_analysis_recovery_release_20261130/field_reuse_audit.json --field-npz /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/cosyne27_checkpoint_20261011/common_panel/raw/COS27_C05_TEMPORAL_TEMPORAL_S99__00_COS27_C05_TEMPORAL_TEMPORAL_S99__COS27_C05_TEMPORAL_TEMPORAL__s99__f100007936/place_fields.npz --output /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/first_hit_control_20261127/complete_panel_recovery_v2/physical/stationary_projected_r1
sha256sum --check --quiet source.sha256

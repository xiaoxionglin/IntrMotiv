#!/bin/bash
#SBATCH --job-name=ACT_NATIVE_R2_20261204
#SBATCH --time=00:45:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
set -euo pipefail
source /home/fr/fr_xl1014/miniforge3/etc/profile.d/conda.sh
conda activate SFgit
cd /work/classic/fr_xl1014-corridor-geometry/IntrMotiv/source_ca3_action_transport_20261113
export PYTHONPATH="$PWD:/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/controller_terminal_binding_v1"
export INTRMOTIV_WORKSPACE_ROOT=/work/classic/fr_xl1014-corridor-geometry
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export XDG_CACHE_HOME=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/ca3_action_transport/cache
export TORCH_HOME=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/runtime/cache/torch
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export WANDB_CACHE_DIR="$XDG_CACHE_HOME/wandb"
export WANDB_DATA_DIR="$XDG_CACHE_HOME/wandb_data"
export WANDB_DIR="$XDG_CACHE_HOME/wandb_runs"
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/${SLURM_JOB_ID}
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_DIR"
# These roots must remain in the allocation even when symlinks are present.
python - <<'AUDIT'
import os
from pathlib import Path
root = Path(os.environ['INTRMOTIV_WORKSPACE_ROOT']).resolve(strict=True)
for name in ('TMPDIR', 'TMP', 'TEMP', 'XDG_CACHE_HOME', 'TORCH_HOME', 'MPLCONFIGDIR', 'WANDB_CACHE_DIR', 'WANDB_DATA_DIR', 'WANDB_DIR'):
    Path(os.environ[name]).resolve().relative_to(root)
probe = Path(os.environ['TMPDIR']) / 'write_fsync_probe'
with probe.open('xb') as handle:
    handle.write(b'workspace-write-fsync-ok\n')
    handle.flush()
    os.fsync(handle.fileno())
probe.unlink()
AUDIT
python - <<'DIAG'
import json,torch
from pathlib import Path
from sf_working_directories.IntrMotiv.tests import test_shared_dg_encoder as fixture
fixture.custom_encoder.make_img_encoder=lambda cfg,space:fixture.TinyVisual()
torch.manual_seed(13)
encoder=fixture.make_encoder('False',dg_context_feedback='none',DG_BN_intercept=-0.2).eval()
obs=fixture.observations(6)
full=encoder.projection_input(obs).detach()[:5]
partitioned=torch.cat([encoder.projection_input({key:value[start:start+3] for key,value in obs.items()}).detach() for start in (0,3)])[:5]
a=fixture.normalization_audit.audit(full,encoder.DG_projection,2e-4)
b=fixture.normalization_audit.audit(partitioned,encoder.DG_projection,2e-4)
diffs={mode:{key:[value,b['modes'][mode][key]] for key,value in values.items() if value!=b['modes'][mode][key]} for mode,values in a['modes'].items()}
report={'torch_version':torch.__version__,'full_vs_partitioned_feature_max_abs':float((full-partitioned).abs().max()),'metric_differences':diffs,'full_batch_report':a,'partitioned_report':b}
Path("/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_r2_20261204/normalization_batch_diagnostic.json").write_text(json.dumps(report,indent=2)+'\n')
DIAG
python -m pytest -q hpc_runs/test_action_memory_audit.py hpc_runs/test_intrmotiv_study.py hpc_runs/test_ca3_action_transport_study.py hpc_runs/test_study_reuse_options.py sf_working_directories/IntrMotiv/tests >"/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_r2_20261204/focused_tests.log" 2>&1
python -m hpc_runs.intrmotiv_study validate hpc_runs/studies/ca3_action_transport_qualification_20261113.study.json >"/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_r2_20261204/study_validation.json"
python -m hpc_runs.ca3_action_native_preflight --study hpc_runs/studies/ca3_action_transport_qualification_20261113.study.json --run-name ACTQ_TAG_R2_S99 --runfiles "$PWD/runfiles" --output "/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_r2_20261204/native_auxiliary.json" >"/work/classic/fr_xl1014-corridor-geometry/IntrMotiv/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/qualification_r2_20261204/native_auxiliary.log" 2>&1

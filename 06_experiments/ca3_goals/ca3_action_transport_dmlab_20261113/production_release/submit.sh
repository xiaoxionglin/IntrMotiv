#!/bin/bash
set -euo pipefail
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
release="$root/source_ca3_action_transport_20261113"
control="$root/SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/production_20261204"
cd "$release"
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
python - <<'PY'
import hashlib, json, sys
from pathlib import Path
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
release=root/'source_ca3_action_transport_20261113'
control=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/production_20261204'
assert not (control/'submission_started.json').exists()
provenance=json.loads((release/'runfiles/provenance.json').read_text())
assert (release/'runfiles/baselab/game_scripts').resolve()==release/'deepmindlab_patch/game_scripts'
binding=root/'SF_hipposlam/runtime/controller_terminal_binding_v1'
files=list(binding.glob('deepmind_lab/*.so'))
assert files, 'Missing qualified native binding'
files += [release/'runfiles/provenance.json', root/'SF_hipposlam/runtime/cache/torch/hub/checkpoints/resnet18-f37072fd.pth', root/'ca3_production_prepare.py', root/'ca3_production_submit.py']
data=dict(python=sys.version,runfiles=provenance,hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(control/'native_input_provenance.json').write_text(json.dumps(data,indent=2)+'\n')
PY
python "$root/ca3_production_submit.py" --study-sha 337e1f96d640092920e6c15be41892fdb795edefc7f10f16e05d19f974230571 --runtime-commit 998bdcee482f4f2d899a95a02f6ae7c0dc93869c > "$control/submission.log" 2>&1 || { tail -40 "$control/submission.log"; exit 1; }
cat "$control/submitted_audit.json"

#!/bin/bash
#SBATCH --job-name=ca3-online-availability
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:20:00
set -euo pipefail
root=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
release="$root/source_ca3_terminal_analysis_20261204"
cd "$release"
test "$(git rev-parse HEAD)" = 574d555dc29ec97bf87cd3061acedca3e9652946
export PYTHONPATH="$release" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR=/work/classic/fr_xl1014-corridor-geometry/tmp/availability_${SLURM_JOB_ID}
export XDG_CACHE_HOME="$root/SF_hipposlam/runtime/ca3_action_transport/cache"
mkdir -p "$TMPDIR"
/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python - <<'PY'
import json
from pathlib import Path
from hpc_runs.intrmotiv_study import load_study
from hpc_runs.intrmotiv_study.discovery import discover_run_directories
from hpc_runs.intrmotiv_study.spec import metric_applies
from hpc_runs.intrmotiv_study.tensorboard import _load_run_histories
root=Path('/work/classic/fr_xl1014-corridor-geometry/IntrMotiv')
study=load_study(Path('hpc_runs/studies/ca3_action_transport_80_20261113.study.json'))
directories=discover_run_directories(study,Path(study.output_root))
rows=[]
for run in study.expand_runs():
    if run.seed!=study.telemetry['trajectory_seed']:continue
    required={study.analysis['step_tag'],*(tag for metric,tag in study.analysis['window_metrics'].items()
        if metric_applies(run,metric,study.analysis.get('metric_where',{})))}
    _,histories=_load_run_histories(run.name,directories[run.name],study.analysis['step_tag'],required,1,False)
    rows.append(dict(run_name=run.name,required=len(required),available=len(histories),
        missing=sorted(tag for tag in required if not histories.get(tag))))
assert len(rows)==8
report=dict(**study.provenance(),passed=all(not r['missing'] for r in rows),rows=rows,
    scope='tag availability only; eight prespecified seed99 cells, no efficacy comparison')
out=root/'SF_hipposlam/train_dir/analysis/ca3_action_transport_20261113/online_availability_20261204/certificate.json'
with out.open('x') as stream:stream.write(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
raise SystemExit(0 if report['passed'] else 1)
PY

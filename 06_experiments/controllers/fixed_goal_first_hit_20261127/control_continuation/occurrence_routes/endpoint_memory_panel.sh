#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated DMLab or analysis job}"
sha256sum --quiet -c endpoint_memory_panel.sha256
release=endpoint_memory_native_r1
if [[ "$1" == aggregate ]]; then
    study=$(dirname "$PWD")
    export PYTHONPATH=$PWD/$release:$PWD
    export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
    export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
    /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python "$release/score_endpoint_memory_panel.py" "$PWD" > "endpoint_memory_panel.$SLURM_JOB_ID.tmp"
    mv "endpoint_memory_panel.$SLURM_JOB_ID.tmp" endpoint_memory_panel.json
else
    goal=$1
    for seed in {847004..847011}; do
        if [[ "$goal" == 2 && "$seed" != 847004 ]] ||
            [[ "$seed" == 847005 && ( "$goal" == 0 || "$goal" == 13 ) ]]; then
            continue
        fi
        bash "$release/retry_risk_pilot.sh" "$goal" "$seed" endpoint_memory
    done
fi

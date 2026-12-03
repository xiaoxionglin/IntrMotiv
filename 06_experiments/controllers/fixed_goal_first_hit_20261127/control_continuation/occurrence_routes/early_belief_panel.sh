#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis or execution job}"
sha256sum --quiet -c early_belief_r2.sha256
sha256sum --quiet -c early_belief_panel.sha256
case "$1" in
    gate|aggregate)
        task=$1
        shift
        study=$(dirname "$PWD")
        export PYTHONPATH=$PWD PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
        export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
        /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python early_belief_panel/score_early_belief.py \
            "$PWD" "$@" > "early_belief_$task.$SLURM_JOB_ID.tmp"
        mv "early_belief_$task.$SLURM_JOB_ID.tmp" "early_belief_$task.json"
        ;;
    run)
        goal=$2
        test -s early_belief_gate.json
        for seed in 847000 847001 847002 847003; do
            if [[ "$goal:$seed" == 13:847000 ]]; then
                continue
            fi
            bash early_belief_r2/pose_belief.sh --early-belief "$goal" "$seed"
        done
        ;;
    *) exit 2 ;;
esac

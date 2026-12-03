#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis or execution job}"
variant=$1
shift
case "$variant" in
    early) release=early_belief_r2 ;;
    compatible) release=compatible_belief_r1 ;;
    *) exit 2 ;;
esac
prefix=${variant}_belief
sha256sum --quiet -c "$release.sha256"
sha256sum --quiet -c "${prefix}_panel.sha256"
case "$1" in
    gate|aggregate)
        task=$1
        shift
        study=$(dirname "$PWD")
        export PYTHONPATH=$PWD PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
        export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
        /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python "${prefix}_panel/score_early_belief.py" \
            "$PWD" "$@" --variant "$variant" > "${prefix}_$task.$SLURM_JOB_ID.tmp"
        mv "${prefix}_$task.$SLURM_JOB_ID.tmp" "${prefix}_$task.json"
        ;;
    run)
        goal=$2
        test -s "${prefix}_gate.json"
        for seed in 847000 847001 847002 847003; do
            if [[ "$goal:$seed" == 13:847000 ]]; then
                continue
            fi
            bash "$release/pose_belief.sh" "--$variant-belief" "$goal" "$seed"
        done
        ;;
    *) exit 2 ;;
esac

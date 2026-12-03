#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis or execution job}"
variant=$1
shift
score_options=()
case "$variant" in
    early) release=early_belief_r2; prefix=early_belief; option=--early-belief ;;
    compatible) release=compatible_belief_r1; prefix=compatible_belief; option=--compatible-belief ;;
    shared_turns) release=shared_turns_native_r1; prefix=shared_turns; option=--shared-turns ;;
    visual_shared_turns)
        release=visual_shared_turns_r1
        prefix=visual_shared_turns
        option=--visual-shared-turns
        score_options+=(--pilot-from-lookahead)
        ;;
    *) exit 2 ;;
esac
sha256sum --quiet -c "$release.sha256"
sha256sum --quiet -c "${prefix}_panel.sha256"
case "$1" in
    gate|aggregate)
        task=$1
        shift
        if [[ "$variant" == visual_shared_turns ]]; then
            sha256sum --quiet -c lookahead_native_r1.sha256
        fi
        study=$(dirname "$PWD")
        export PYTHONPATH=$PWD PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
        export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
        /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python "${prefix}_panel/score_early_belief.py" \
            "$PWD" "$@" --variant "$variant" "${score_options[@]}" > "${prefix}_$task.$SLURM_JOB_ID.tmp"
        mv "${prefix}_$task.$SLURM_JOB_ID.tmp" "${prefix}_$task.json"
        ;;
    run)
        goal=$2
        test -s "${prefix}_gate.json"
        for seed in 847000 847001 847002 847003; do
            if [[ "$goal:$seed" == 13:847000 ]]; then
                continue
            fi
            bash "$release/pose_belief.sh" "$option" "$goal" "$seed"
        done
        ;;
    *) exit 2 ;;
esac

#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires an allocated analysis or execution job}"
variant=$1
shift
score_options=()
scorer=score_early_belief.py
case "$variant" in
    early) release=early_belief_r2; prefix=early_belief; option=--early-belief ;;
    compatible) release=compatible_belief_r1; prefix=compatible_belief; option=--compatible-belief ;;
    shared_turns) release=shared_turns_native_r1; prefix=shared_turns; option=--shared-turns ;;
    target_only) release=target_only_native_r1; prefix=target_only; option=--target-only ;;
    arrival_slack) release=arrival_slack_native_r1; prefix=arrival_slack; option=--arrival-slack ;;
    arrival_events) release=arrival_events_native_r1; prefix=arrival_events; option=--arrival-events ;;
    tight_endpoint) release=tight_endpoint_native_r1; prefix=tight_endpoint; option=--tight-endpoint ;;
    endpoint_prospective)
        release=endpoint_prospective_native_r1
        prefix=endpoint_prospective
        option=--endpoint-prospective
        scorer=score_endpoint_prospective.py
        ;;
    spread_execution)
        release=spread_execution_r1
        prefix=spread_execution
        option=--spread-replica
        scorer=score_spread_execution.py
        ;;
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
        if [[ "$variant" != spread_execution && "$variant" != endpoint_prospective ]]; then
            score_options+=(--variant "$variant")
        fi
        /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python "${prefix}_panel/$scorer" \
            "$PWD" "$@" "${score_options[@]}" > "${prefix}_$task.$SLURM_JOB_ID.tmp"
        mv "${prefix}_$task.$SLURM_JOB_ID.tmp" "${prefix}_$task.json"
        ;;
    run)
        goal=$2
        test -s "${prefix}_gate.json"
        seeds=(847000 847001 847002 847003)
        if [[ "$variant" == endpoint_prospective ]]; then
            readarray -t seeds < <(PYTHONPATH="$PWD/$release" /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python \
                -c 'from endpoint_prospective import CONFIRMATION_SEEDS; print(*CONFIRMATION_SEEDS, sep=chr(10))')
            [[ "${#seeds[@]}" -eq 8 ]]
        fi
        for seed in "${seeds[@]}"; do
            if [[ "$goal:$seed" == 13:847000 ]]; then
                continue
            fi
            if [[ ( "$variant" == arrival_slack || "$variant" == arrival_events || "$variant" == tight_endpoint ) && "$seed" == 847000 &&
                  ( "$goal" == 0 || "$goal" == 4 ) ]]; then
                continue
            fi
            args=("$option")
            if [[ "$variant" == spread_execution ]]; then
                args+=("$((seed - 847000))")
            fi
            bash "$release/pose_belief.sh" "${args[@]}" "$goal" "$seed"
        done
        ;;
    *) exit 2 ;;
esac

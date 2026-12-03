#!/bin/bash
set -euo pipefail
variant=${2:-early}
case "$variant" in
    early) release=early_belief_r2; prefix=early_belief ;;
    compatible) release=compatible_belief_r1; prefix=compatible_belief ;;
    shared_turns) release=shared_turns_native_r1; prefix=shared_turns ;;
    visual_shared_turns) release=visual_shared_turns_r1; prefix=visual_shared_turns ;;
    target_only) release=target_only_native_r1; prefix=target_only ;;
    arrival_slack) release=arrival_slack_native_r1; prefix=arrival_slack ;;
    arrival_events) release=arrival_events_native_r1; prefix=arrival_events ;;
    tight_endpoint) release=tight_endpoint_native_r1; prefix=tight_endpoint ;;
    endpoint_prospective) release=endpoint_prospective_native_r1; prefix=endpoint_prospective ;;
    spread_execution) release=spread_execution_r1; prefix=spread_execution ;;
    *) exit 2 ;;
esac
sha256sum --quiet -c "$release.sha256"
sha256sum --quiet -c "${prefix}_panel.sha256"
cpu=(-p cpu -C milan --exclude=n3102,n3507 -o slurm/%j.out -e slurm/%j.err)
worker=${prefix}_panel/early_belief_panel.sh
jobs=${prefix}_jobs.tsv
submit=false
if [[ "${1:-}" == --submit ]]; then
    submit=true
    exec 9>"${prefix}_registration.lock"
    flock -n 9
    touch "$jobs"
fi

register() {
    local name=$1
    shift
    if ! $submit; then
        printf '%q ' sbatch "$@" >&2
        printf '\n' >&2
        printf '%s\n' "$name"
        return
    fi
    local id
    id=$(awk -v name="$name" '$1 == name {print $2}' "$jobs")
    if [[ -z "$id" ]]; then
        id=$(sbatch --parsable "$@")
        id=${id%%;*}
        printf '%s %s\n' "$name" "$id" >> "$jobs"
    fi
    printf '%s\n' "$id"
}

if [[ "$variant" == visual_shared_turns ]]; then
    pilot=$(cat lookahead_native_r1.job)
else
    pilot=$(cat "$release.job")
fi
pilot_dependency=(--dependency="afterok:$pilot" --kill-on-invalid-dep=yes)
if $submit; then
    case "$(sacct -X -n -P -j "$pilot" -o State)" in
        COMPLETED) pilot_dependency=() ;;
        RUNNING|PENDING) ;;
        *) printf 'Pilot is unavailable or failed\n' >&2; exit 1 ;;
    esac
fi
gate_args=(13 847000)
if [[ "$variant" == spread_execution ]]; then
    gate_args=(0 "${gate_args[@]}")
fi
gate=$(register gate "${pilot_dependency[@]}" "${cpu[@]}" -c 1 --mem=2G -t 00:04:00 \
                -J "${prefix}_gate" "$worker" "$variant" gate "${gate_args[@]}")
gate_dependency=(--dependency="afterok:$gate" --kill-on-invalid-dep=yes)
if $submit && [[ -s "${prefix}_gate.json" ]]; then
    gate_dependency=()
fi

ids=()
for goal in {0..15}; do
    ids+=("$(register "$goal" "${gate_dependency[@]}" "${cpu[@]}" -c 2 --mem=12G -t 00:45:00 \
                      -J "${prefix}_$goal" "$worker" "$variant" run "$goal")")
done
deps=$(IFS=:; printf '%s' "${ids[*]}")
if [[ "$variant" == arrival_events ]]; then
    slack_aggregate=$(awk '$1 == "aggregate" {print $2}' arrival_slack_jobs.tsv)
    [[ "$slack_aggregate" =~ ^[0-9]+$ ]]
    deps="$deps:$slack_aggregate"
fi
register aggregate --dependency="afterok:$deps" --kill-on-invalid-dep=yes "${cpu[@]}" \
         -c 1 --mem=2G -t 00:05:00 -J "${prefix}_aggregate" "$worker" "$variant" aggregate
if $submit; then
    cat "$jobs"
fi

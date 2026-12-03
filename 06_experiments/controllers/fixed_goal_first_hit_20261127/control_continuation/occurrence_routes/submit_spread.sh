#!/bin/bash
set -euo pipefail
sha256sum --quiet -c release.sha256
kind=${2:-spread}
collect_args=()
replicas=(1 2 3)
case "$kind" in
    spread) scorer=score_spread ;;
    policy) scorer=score_policy_collection; collect_args+=(--policy) ;;
    endpoint_replay) scorer=score_endpoint_replay; collect_args+=(--endpoint-replay); replicas=(0 1 2 3) ;;
    *) exit 2 ;;
esac
sha256sum --quiet -c "$scorer.sha256"
pilot=$(cat "${kind}_pilot.job")
log=(-o slurm/%j.out -e slurm/%j.err)
cpu=(-p cpu -C milan --exclude=n3102,n3107,n3507)
jobs=${kind}_jobs.tsv
submit=false
if [[ "${1:-}" == --submit ]]; then
    submit=true
    exec 9>"${kind}_registration.lock"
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

pilot_dependency=(--dependency="afterok:$pilot" --kill-on-invalid-dep=yes)
if $submit; then
    case "$(sacct -X -n -P -j "$pilot" -o State)" in
        COMPLETED) pilot_dependency=() ;;
        RUNNING|PENDING) ;;
        *) printf 'Pilot is unavailable or failed\n' >&2; exit 1 ;;
    esac
fi
gate=$(register gate "${pilot_dependency[@]}" "${cpu[@]}" "${log[@]}" -c 2 --mem=8G \
                -t 00:08:00 -J "${kind}_gate" "$scorer.sh" --pilot)
ids=()
for replica in "${replicas[@]}"; do
    ids+=("$(register "$replica" --dependency="afterok:$gate" --kill-on-invalid-dep=yes \
        "${cpu[@]}" "${log[@]}" -c 2 --mem=12G -t 00:35:00 \
        -J "${kind}_collection_$replica" collect_spread.sh "${collect_args[@]}" "$replica")")
done
deps=$(IFS=:; printf '%s' "${ids[*]}")
register aggregate --dependency="afterok:$deps" --kill-on-invalid-dep=yes "${cpu[@]}" "${log[@]}" \
    -c 2 --mem=8G -t 00:15:00 -J "${kind}_aggregate" "$scorer.sh"
if $submit; then
    cat "$jobs"
fi

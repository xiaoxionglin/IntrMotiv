#!/bin/bash
set -euo pipefail
sha256sum --quiet -c release.sha256
sha256sum --quiet -c score_spread.sha256
pilot=$(cat spread_pilot.job)
log=(-o slurm/%j.out -e slurm/%j.err)
cpu=(-p cpu -C milan --exclude=n3102,n3107,n3507)
jobs=spread_jobs.tsv
submit=false
if [[ "${1:-}" == --submit ]]; then
    submit=true
    exec 9>spread_registration.lock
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
                -t 00:08:00 -J spread_gate score_spread.sh --pilot)
ids=()
for replica in 1 2 3; do
    ids+=("$(register "$replica" --dependency="afterok:$gate" --kill-on-invalid-dep=yes \
        "${cpu[@]}" "${log[@]}" -c 2 --mem=12G -t 00:35:00 \
        -J "spread_collection_$replica" collect_spread.sh "$replica")")
done
deps=$(IFS=:; printf '%s' "${ids[*]}")
register aggregate --dependency="afterok:$deps" --kill-on-invalid-dep=yes "${cpu[@]}" "${log[@]}" \
    -c 2 --mem=8G -t 00:15:00 -J spread_aggregate score_spread.sh
if $submit; then
    cat "$jobs"
fi

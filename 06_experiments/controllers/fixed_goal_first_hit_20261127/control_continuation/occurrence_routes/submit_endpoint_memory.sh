#!/bin/bash
# Render the batch before submitting. The ledger is created only once.
set -euo pipefail
release=endpoint_memory_native_r1
sha256sum --quiet -c endpoint_memory_panel.sha256
case "${1:-}" in
    '') launch=false ;;
    --submit) launch=true ;;
    *) exit 2 ;;
esac
ledger=$release/full_panel_jobs.tsv
if $launch; then
    (set -o noclobber; : > "$ledger")
fi
job() {
    local name=$1
    shift
    local args=(sbatch --parsable --partition=cpu --account=bw21j002 --cpus-per-task=2 --mem=12G
        "--output=$release/slurm_%j.out" "--job-name=$name" "$@")
    if $launch; then
        local id
        id=$("${args[@]}")
        printf '%s\t%s\t' "$id" "$name" >> "$ledger"
        printf '%q ' "${args[@]}" >> "$ledger"
        printf '\n' >> "$ledger"
        printf '%s\n' "$id"
    else
        printf '%q ' "${args[@]}" >&2
        printf '\n' >&2
        printf '%s\n' "$name"
    fi
}
jobs=()
for goal in {0..15}; do
    jobs+=("$(job "dg-memory-panel-$goal" --time=02:00:00 "$release/endpoint_memory_panel.sh" "$goal")")
done
dependency=$(IFS=:; printf '%s' "${jobs[*]}")
job dg-memory-panel-score --time=00:10:00 "--dependency=afterok:$dependency" "$release/endpoint_memory_panel.sh" aggregate

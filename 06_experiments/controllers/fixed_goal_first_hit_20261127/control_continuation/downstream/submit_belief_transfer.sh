#!/bin/bash
# Render the exact batch first. The launch ledger blocks accidental resubmission.
set -euo pipefail
sha256sum --quiet -c panel.sha256
read -r parity < parity_job.txt
[[ "$parity" =~ ^[0-9]+$ ]]
common=(--partition=cpu --account=bw21j002 --cpus-per-task=2 --mem=12G '--output=slurm/%x_%j.out')
case "${1:-}" in
    '') launch=false ;;
    --submit) launch=true ;;
    *) exit 2 ;;
esac
if $launch; then
    (set -o noclobber; : > transfer_jobs.tsv)
fi
job() {
    local name=$1
    shift
    local args=(sbatch --parsable "${common[@]}" "--job-name=$name" "$@")
    if $launch; then
        local id
        id=$("${args[@]}")
        printf '%s\t%s\t' "$id" "$name" >> transfer_jobs.tsv
        printf '%q ' "${args[@]}" >> transfer_jobs.tsv
        printf '\n' >> transfer_jobs.tsv
        printf '%s\n' "$id"
    else
        printf '%q ' "${args[@]}" >&2
        printf '\n' >&2
        printf '%s\n' "$name"
    fi
}
gate=$(job dg-endpoint-gate --time=00:20:00 --dependency="afterok:$parity" belief_transfer_panel.sh gate)
results=()
for seed in 1 2 3; do
    for arm in manager blind; do
        results+=("$(job "dg-endpoint-$arm-$seed" --time=04:00:00 --dependency="afterok:$gate" belief_transfer_panel.sh result "$arm" "$seed")")
    done
done
dependency=$(IFS=:; printf '%s' "${results[*]}")
job dg-endpoint-aggregate --time=00:05:00 --dependency="afterok:$dependency" belief_transfer_panel.sh aggregate

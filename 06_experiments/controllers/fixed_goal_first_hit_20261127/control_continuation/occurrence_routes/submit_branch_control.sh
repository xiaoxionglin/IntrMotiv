#!/bin/bash
set -euo pipefail
pilot=8987862
sha256sum --quiet -c branch_control.sha256
exec 9>branch_control_registration.lock
flock -n 9
for goal in {0..15}; do
    job=(sbatch --parsable --dependency="afterok:$pilot" --kill-on-invalid-dep=yes
         -p cpu -C milan --exclude=n3102,n3507 -c 2 --mem=12G -t 00:45:00
         -J "branch_control_${goal}" -o slurm/%j.out -e slurm/%j.err branch_control_block.sh "$goal")
    if [[ "${1:-}" == --submit ]]; then
        [[ ! -f branch_control_jobs.tsv ]] ||
            ! awk -v goal="$goal" '$1 == goal {found=1} END {exit !found}' branch_control_jobs.tsv || continue
        id=$("${job[@]}")
        printf '%s %s\n' "$goal" "${id%%;*}" | tee -a branch_control_jobs.tsv
    else
        printf '%q ' "${job[@]}"
        printf '\n'
    fi
done

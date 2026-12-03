#!/bin/bash
set -euo pipefail

pilot=8987992
cohort=(847000 847001 847002 847003)
sha256sum --quiet -c pose_belief.sha256
exec 9>pose_belief_registration.lock
flock -n 9
for goal in {0..15}; do
    job=(sbatch --parsable --dependency="afterok:$pilot" --kill-on-invalid-dep=yes
         -p cpu -C milan --exclude=n3102,n3507 -c 2 --mem=12G -t 00:45:00
         -J "pose_belief_${goal}" -o slurm/%j.out -e slurm/%j.err pose_belief_block.sh "$goal" "${cohort[@]}")
    if [[ "${1:-}" == --submit ]]; then
        [[ ! -f pose_belief_jobs.tsv ]] || ! awk -v goal="$goal" '$1 == goal {found=1} END {exit !found}' pose_belief_jobs.tsv || continue
        id=$("${job[@]}")
        printf '%s %s\n' "$goal" "${id%%;*}" | tee -a pose_belief_jobs.tsv
    else
        printf '%q ' "${job[@]}"
        printf '\n'
    fi
done

#!/bin/bash
set -euo pipefail
sha256sum --quiet -c release.sha256
for mode in member blind; do
    goals=({0..15})
    if [[ "$mode" == blind ]]; then goals=(0); fi
    for goal in "${goals[@]}"; do
        job=(sbatch --parsable --dependency=afterok:8987348 --kill-on-invalid-dep=yes
             -p cpu -C milan --exclude=n3507 -c 2 --mem=12G -t 00:45:00
             -J "dg_pickup_${mode}_${goal}" -o slurm/%j.out -e slurm/%j.err
             panel.sh "$mode" 0 --panel-goal "$goal")
        if [[ "${1:-}" == --submit ]]; then
            id=$("${job[@]}")
            printf '%s %s %s\n' "$mode" "$goal" "$id" | tee -a submitted.tsv
        else
            printf '%q ' "${job[@]}"
            printf '\n'
        fi
    done
done

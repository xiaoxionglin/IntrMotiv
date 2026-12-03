#!/bin/bash
set -euo pipefail
sha256sum --quiet -c release.sha256
for block in {33..47}; do
    job=(sbatch --parsable --dependency=afterok:8987431 --kill-on-invalid-dep=yes
         -p cpu -C milan --exclude=n3507 -c 2 --mem=12G -t 00:25:00
         -J "label_occurrence_${block}" -o slurm/%j.out -e slurm/%j.err run.sh "$block")
    if [[ "${1:-}" == --submit ]]; then
        id=$("${job[@]}")
        printf '%s %s\n' "$block" "$id" | tee -a submitted.tsv
    else
        printf '%q ' "${job[@]}"
        printf '\n'
    fi
done

#!/bin/bash
set -euo pipefail
sha256sum --quiet -c release.sha256
for first in 0 8 12 14; do
    for second in 0 8 12 14; do
        job=(sbatch --parsable --dependency=afterok:8987393 --kill-on-invalid-dep=yes
             -p cpu -C milan --exclude=n3507 -c 2 --mem=12G -t 00:45:00
             -J "dg_switch_${first}_${second}" -o slurm/%j.out -e slurm/%j.err
             switch.sh member 0 --panel-goal "$first" --second-goal "$second")
        if [[ "${1:-}" == --submit ]]; then
            id=$("${job[@]}")
            printf '%s %s %s\n' "$first" "$second" "$id" | tee -a submitted.tsv
        else
            printf '%q ' "${job[@]}"
            printf '\n'
        fi
    done
done

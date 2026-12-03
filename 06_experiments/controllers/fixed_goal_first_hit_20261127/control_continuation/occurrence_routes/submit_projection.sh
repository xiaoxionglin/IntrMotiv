#!/bin/bash
set -euo pipefail

pilot=8987688
common=(sbatch --parsable --kill-on-invalid-dep=yes -p cpu -C milan
        --exclude=n3102,n3507 -c 2 --mem=12G -t 00:25:00 -o slurm/%j.out -e slurm/%j.err)
sha256sum --quiet -c release.sha256
sha256sum --quiet -c score_projection.sha256
exec 9>registration.lock
flock -n 9

submit() {
    local label=$1 job
    shift
    if [[ -f projection_jobs.tsv ]]; then
        job=$(awk -v label="$label" '$1 == label {print $2}' projection_jobs.tsv)
        if [[ -n "$job" ]]; then
            printf '%s\n' "$job"
            return
        fi
    fi
    job=$("${common[@]}" "$@")
    job=${job%%;*}
    printf '%s %s\n' "$label" "$job" >> projection_jobs.tsv
    printf '%s\n' "$job"
}

if [[ "${1:-}" != --submit ]]; then
    for block in {33..47}; do
        printf '%q ' "${common[@]}" "--dependency=afterok:$pilot" -J "pre_dg_${block}" projection.sh "$block"
        printf '\n'
    done
    printf '%s\n' 'Run score_projection.sh after all 16 capture jobs complete.'
    exit
fi
all=$pilot
for block in {33..47}; do
    id=$(submit "$block" "--dependency=afterok:$pilot" -J "pre_dg_${block}" projection.sh "$block")
    all=$all:$id
done
submit analysis "--dependency=afterok:$all" -J pre_dg_analysis score_projection.sh

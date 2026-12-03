#!/bin/bash
set -euo pipefail
pilot=8987850
common=(sbatch --parsable --kill-on-invalid-dep=yes -p cpu -C milan
        --exclude=n3102,n3507 -c 2 --mem=12G -t 00:25:00 -o slurm/%j.out -e slurm/%j.err)
sha256sum --quiet -c release.sha256
sha256sum --quiet -c analysis.sha256
exec 9>registration.lock
flock -n 9

submit() {
    local label=$1 job
    shift
    if [[ -f branch_jobs.tsv ]]; then
        job=$(awk -v label="$label" '$1 == label {print $2}' branch_jobs.tsv)
        if [[ -n "$job" ]]; then
            printf '%s\n' "$job"
            return
        fi
    fi
    job=$("${common[@]}" "$@")
    job=${job%%;*}
    printf '%s %s\n' "$label" "$job" >> branch_jobs.tsv
    printf '%s\n' "$job"
}
if [[ "${1:-}" != --submit ]]; then
    for replica in 1 2 3; do
        printf '%q ' "${common[@]}" "--dependency=afterok:$pilot" -J "branch_${replica}" collect_branches.sh "$replica"
        printf '\n'
    done
    printf '%s\n' 'Run score_branches.sh after all four paired replicas complete.'
    exit
fi
all=$pilot
for replica in 1 2 3; do
    id=$(submit "$replica" "--dependency=afterok:$pilot" -J "branch_${replica}" collect_branches.sh "$replica")
    all=$all:$id
done
submit analysis "--dependency=afterok:$all" -J branch_analysis score_branches.sh

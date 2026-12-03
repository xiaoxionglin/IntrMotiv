#!/bin/bash
set -euo pipefail

failed_preflight=8987431
common=(sbatch --parsable --kill-on-invalid-dep=yes -p cpu -C milan
        --exclude=n3102,n3507 -c 2 --mem=12G -t 00:25:00 -o slurm/%j.out -e slurm/%j.err)
sha256sum --quiet -c release.sha256
sha256sum --quiet -c analysis.sha256
sha256sum --quiet -c execution.sha256

# Record each accepted job so a partial submission can be resumed safely.
submit() {
    local label=$1 job
    shift
    if [[ -f recovery_jobs.tsv ]]; then
        job=$(awk -v label="$label" '$1 == label {print $2}' recovery_jobs.tsv)
        if [[ -n "$job" ]]; then
            printf '%s\n' "$job"
            return
        fi
    fi
    job=$("${common[@]}" "$@")
    job=${job%%;*}
    printf '%s %s\n' "$label" "$job" >> recovery_jobs.tsv
    printf '%s\n' "$job"
}

if [[ "${1:-}" != --submit ]]; then
    printf '%q ' "${common[@]}" "--dependency=afternotok:$failed_preflight" run.sh 32
    printf '\n'
    printf '%s\n' 'On successful recovery of block 32, replay blocks 33–47, then run analysis and execution preflight.'
    exit
fi
exec 9>recovery_registration.lock
flock -n 9
first=$(submit block_32 "--dependency=afternotok:$failed_preflight" -J occurrence_recovery_32 run.sh 32)
all=$first
for block in {33..47}; do
    id=$(submit "block_$block" "--dependency=afterok:$first" -J "occurrence_recovery_$block" run.sh "$block")
    all=$all:$id
done
analysis=$(submit analysis "--dependency=afterok:$all" -J occurrence_recovery_analysis analyze.sh)
submit execution "--dependency=afterok:$analysis" -J occurrence_recovery_execution execute.sh --preflight

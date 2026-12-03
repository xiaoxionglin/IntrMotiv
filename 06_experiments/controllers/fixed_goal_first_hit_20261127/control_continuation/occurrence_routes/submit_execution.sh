#!/bin/bash
set -euo pipefail

pilot=8987509
cohort=(847000 847001 847002 847003)
python_bin=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
sha256sum --quiet -c execution.sha256
readarray -t goals < <("$python_bin" -c 'import json; d=json.load(open("physical_panel.json")); print(*(x["goal"] for x in d if len(x["targets"]) == 2), sep="\n")')
[[ "${#goals[@]}" -gt 0 ]]
exec 9>execution_registration.lock
flock -n 9
for goal in "${goals[@]}"; do
    job=(sbatch --parsable --dependency="afterok:$pilot" --kill-on-invalid-dep=yes
         -p cpu -C milan --exclude=n3102,n3507 -c 2 --mem=12G -t 00:45:00
         -J "occurrence_panel_${goal}" -o slurm/%j.out -e slurm/%j.err execution_block.sh "$goal" "${cohort[@]}")
    if [[ "${1:-}" == --submit ]]; then
        [[ ! -f execution_jobs.tsv ]] || ! awk -v goal="$goal" '$1 == goal {found=1} END {exit !found}' execution_jobs.tsv || continue
        id=$("${job[@]}")
        printf '%s %s\n' "$goal" "${id%%;*}" | tee -a execution_jobs.tsv
    else
        printf '%q ' "${job[@]}"
        printf '\n'
    fi
done

#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires allocated native or analysis job}"
sha256sum --quiet -c panel.sha256
python=/home/fr/fr_xl1014/.conda/envs/SFgit/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
case "$1" in
    gate)
        test -s parity_manager_1.json
        bash belief_transfer.sh manager 1 smoke
        bash belief_transfer.sh blind 1 smoke
        "$python" score_belief_transfer.py . --worker endpoint --smoke > "gate.$SLURM_JOB_ID.tmp"
        mv "gate.$SLURM_JOB_ID.tmp" gate.json
        ;;
    aggregate)
        "$python" score_belief_transfer.py . --worker endpoint \
            --panel ../occurrence_bank_20261203_r1/physical_panel.json > "aggregate.$SLURM_JOB_ID.tmp"
        mv "aggregate.$SLURM_JOB_ID.tmp" aggregate.json
        ;;
    result)
        test -s gate.json
        bash belief_transfer.sh "$2" "$3" result
        ;;
    *) exit 2 ;;
esac

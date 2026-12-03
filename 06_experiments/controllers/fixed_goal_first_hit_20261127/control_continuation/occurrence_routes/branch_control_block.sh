#!/bin/bash
set -euo pipefail

goal=$1
for replica in 0 1 2 3; do
    seed=$((847000 + replica))
    bash branch_control.sh "$goal" "$seed" --branch-replica "$replica"
done

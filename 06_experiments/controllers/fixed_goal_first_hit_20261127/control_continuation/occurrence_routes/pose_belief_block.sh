#!/bin/bash
set -euo pipefail

goal=$1
shift
for seed in "$@"; do
    bash pose_belief.sh "$goal" "$seed"
done

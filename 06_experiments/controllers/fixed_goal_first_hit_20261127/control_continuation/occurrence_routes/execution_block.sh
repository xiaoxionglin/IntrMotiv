#!/bin/bash
set -euo pipefail

goal=$1
shift
for seed in "$@"; do
    bash execute.sh "$goal" "$seed"
done

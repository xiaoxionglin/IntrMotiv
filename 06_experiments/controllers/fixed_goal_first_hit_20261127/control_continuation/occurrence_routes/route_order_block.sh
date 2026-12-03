#!/bin/bash
set -euo pipefail

goal=$1
shift
for seed in "$@"; do
    bash route_order.sh "$goal" "$seed"
done

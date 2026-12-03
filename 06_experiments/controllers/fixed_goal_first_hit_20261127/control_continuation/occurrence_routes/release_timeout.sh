#!/bin/bash
set -euo pipefail

original=8987431
replacement=8987492
[[ $(sacct -X --noheader -P -j "$original" -o State) == TIMEOUT ]]
old=$(scontrol show job -o "$original")
new=$(scontrol show job -o "$replacement")
[[ " $old " == *" JobState=COMPLETING "* && " $old " == *" Reason=TimeLimit "* ]]
[[ " $new " == *" JobState=PENDING "* && " $new " == *" Dependency=afternotok:$original(unfulfilled) "* ]]
[[ " $new " == *" ExcNodeList=n[3102,3507] "* ]]
[[ $(scontrol show node -o n3102) == *NOT_RESPONDING* ]]
{
    date -Is
    printf '%s\n%s\n' "$old" "$new"
    scontrol update "JobId=$replacement" 'Dependency='
    scontrol show job -o "$replacement"
} > timeout_release.log

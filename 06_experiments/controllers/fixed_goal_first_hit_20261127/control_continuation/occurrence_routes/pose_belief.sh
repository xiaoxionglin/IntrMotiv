#!/bin/bash
set -euo pipefail
: "${SLURM_JOB_ID:?requires allocated native execution}"
project=/work/classic/fr_xl1014-corridor-geometry/IntrMotiv
study=$project/SF_hipposlam/train_dir/analysis/first_hit_control_20261127
runtime=$project/SF_hipposlam/runtime
[[ "$PWD" == "$study"/occurrence_bank_20261203_r1 ]]
export INTRMOTIV_WORKSPACE_ROOT=/work/classic/fr_xl1014-corridor-geometry
export INTRMOTIV_RUNTIME_SOURCE=$project/source_first_hit_control_20261127_r3
export PYTHONPATH=$INTRMOTIV_RUNTIME_SOURCE:$runtime/torch_cuda_2_9_1:$runtime/controller_terminal_binding_v1
export PYTHONUSERBASE=$study/native_runtime_scipy_20261130_r1/userbase
export PATH=$study/native_runtime_scipy_20261130_r1/bin:$PATH
export TORCH_HOME=$runtime/cache/torch PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
export TMPDIR=$PWD/tmp/$SLURM_JOB_ID XDG_CACHE_HOME=$PWD/cache MPLCONFIGDIR=$PWD/matplotlib
export DMLAB_CACHE_DIR=$PWD/dmlab_cache WANDB_DIR=$PWD/wandb WANDB_DATA_DIR=$PWD/wandb_data WANDB_CACHE_DIR=$PWD/wandb_cache
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$DMLAB_CACHE_DIR" "$WANDB_DIR" "$WANDB_DATA_DIR" "$WANDB_CACHE_DIR"
sha256sum --quiet -c pose_belief.sha256
if [[ "${1:-}" == --arrival-view-replay-tight ]]; then
    shift
    sha256sum --quiet -c arrival_view_replay_tight_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python arrival_view_replay_tight_native_r1/replay_arrival_view.py "$@" --variant tight_endpoint
fi
if [[ "${1:-}" == --arrival-view-replay ]]; then
    shift
    sha256sum --quiet -c arrival_view_replay_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python arrival_view_replay_native_r1/replay_arrival_view.py "$@"
fi
if [[ "${1:-}" == --tight-endpoint ]]; then
    shift
    sha256sum --quiet -c tight_endpoint_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python tight_endpoint_native_r1/act.py "$@" --tight-endpoint
fi
if [[ "${1:-}" == --memory-splice ]]; then
    shift
    sha256sum --quiet -c memory_splice_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python memory_splice_native_r1/score_memory_splice.py "$@"
fi
if [[ "${1:-}" == --contingent-prospective ]]; then
    shift
    sha256sum --quiet -c contingent_prospective_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python contingent_prospective_r1/relative_prospective.py "$@" --contingent
fi
if [[ "${1:-}" == --relative-prospective ]]; then
    shift
    sha256sum --quiet -c relative_prospective_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python relative_prospective_r1/relative_prospective.py "$@"
fi
if [[ "${1:-}" == --local-pose-relative-missing ]]; then
    shift
    sha256sum --quiet -c local_pose_relative_missing_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_relative_missing_r1/score_local_pose_rescue.py "$@" --visual missing
fi
if [[ "${1:-}" == --local-pose-relative-repeat ]]; then
    shift
    sha256sum --quiet -c local_pose_relative_repeat_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_relative_repeat_r1/score_local_pose_rescue.py "$@" --visual repeat
fi
if [[ "${1:-}" == --local-pose-belief-support ]]; then
    shift
    sha256sum --quiet -c local_pose_belief_support_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_belief_support_r1/score_local_pose_rescue.py "$@" --visual support
fi
if [[ "${1:-}" == --local-pose-relative-posterior ]]; then
    shift
    sha256sum --quiet -c local_pose_relative_posterior_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_relative_posterior_r1/score_local_pose_rescue.py "$@" --visual posterior
fi
if [[ "${1:-}" == --local-pose-relative-audit ]]; then
    shift
    sha256sum --quiet -c local_pose_relative_audit_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_relative_audit_r1/score_local_pose_rescue.py "$@" --visual audit
fi
if [[ "${1:-}" == --local-pose-visual-relative ]]; then
    shift
    arm=$1
    shift
    sha256sum --quiet -c local_pose_visual_relative_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_visual_relative_native_r1/score_local_pose_rescue.py "$@" --visual "$arm"
fi
if [[ "${1:-}" == --local-pose-relative ]]; then
    shift
    sha256sum --quiet -c local_pose_relative_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_relative_native_r1/score_local_pose_rescue.py "$@" --relative
fi
if [[ "${1:-}" == --local-pose-refine ]]; then
    shift
    sha256sum --quiet -c local_pose_refine_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_refine_native_r1/score_local_pose_rescue.py "$@" --refine
fi
if [[ "${1:-}" == --local-pose-transport ]]; then
    shift
    sha256sum --quiet -c local_pose_transport_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_transport_native_r1/score_local_pose_rescue.py "$@" --transport
fi
if [[ "${1:-}" == --local-pose-union ]]; then
    shift
    sha256sum --quiet -c local_pose_union_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_union_native_r1/score_local_pose_rescue.py "$@" --union
fi
if [[ "${1:-}" == --local-pose-rescue ]]; then
    shift
    sha256sum --quiet -c local_pose_rescue_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python local_pose_rescue_native_r1/score_local_pose_rescue.py "$@"
fi
if [[ "${1:-}" == --mixed-memory ]]; then
    shift
    sha256sum --quiet -c mixed_memory_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python mixed_memory_native_r1/score_mixed_memory_native.py "$@"
fi
if [[ "${1:-}" == --raw-worker ]]; then
    shift
    sha256sum --quiet -c raw_worker_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python raw_worker_native_r1/score_raw_worker_native.py "$@"
fi
if [[ "${1:-}" == --memory-reset-value ]]; then
    shift
    sha256sum --quiet -c memory_reset_value_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python memory_reset_value_native_r1/score_memory_reset_value.py "$@"
fi
if [[ "${1:-}" == --memory-divergence ]]; then
    shift
    sha256sum --quiet -c memory_divergence_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python memory_divergence_native_r1/score_memory_divergence.py "$@"
fi
if [[ "${1:-}" == --endpoint-memory-split ]]; then
    shift
    sha256sum --quiet -c endpoint_memory_split_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python endpoint_memory_split_native_r1/act.py "$@" --endpoint-memory-split
fi
if [[ "${1:-}" == --endpoint-memory ]]; then
    shift
    sha256sum --quiet -c endpoint_memory_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python endpoint_memory_native_r1/act.py "$@" --endpoint-memory
fi
if [[ "${1:-}" == --endpoint-prospective ]]; then
    shift
    sha256sum --quiet -c endpoint_prospective_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python endpoint_prospective_native_r1/act.py "$@" --endpoint-prospective
fi
if [[ "${1:-}" == --heading-support ]]; then
    shift
    sha256sum --quiet -c heading_support_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python heading_support_native_r1/act.py "$@" --heading-support
fi
if [[ "${1:-}" == --event-localization ]]; then
    shift
    sha256sum --quiet -c event_localization_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python event_localization_native_r1/act.py "$@" --event-localization
fi
if [[ "${1:-}" == --arrival-events ]]; then
    shift
    sha256sum --quiet -c arrival_events_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python arrival_events_native_r1/act.py "$@" --arrival-events
fi
if [[ "${1:-}" == --arrival-slack ]]; then
    shift
    sha256sum --quiet -c arrival_slack_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python arrival_slack_native_r1/act.py "$@" --arrival-slack
fi
if [[ "${1:-}" == --retry-risk ]]; then
    shift
    sha256sum --quiet -c retry_risk_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python retry_risk_native_r1/act.py "$@" --retry-risk
fi
if [[ "${1:-}" == --target-only ]]; then
    shift
    sha256sum --quiet -c target_only_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python target_only_native_r1/act.py "$@" --target-only
fi
if [[ "${1:-}" == --spread-replica ]]; then
    shift
    replica=$1
    shift
    sha256sum --quiet -c spread_execution_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python spread_execution_r1/act.py "$@" --spread-replica "$replica"
fi
if [[ "${1:-}" == --lookahead ]]; then
    shift
    sha256sum --quiet -c lookahead_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python lookahead_native_r1/act.py "$@" --lookahead
fi
if [[ "${1:-}" == --visual-shared-turns ]]; then
    shift
    sha256sum --quiet -c visual_shared_turns_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python visual_shared_turns_r1/act.py "$@" --visual-shared-turns
fi
if [[ "${1:-}" == --shared-turns ]]; then
    shift
    sha256sum --quiet -c shared_turns_native_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python shared_turns_native_r1/act.py "$@" --shared-turns
fi
if [[ "${1:-}" == --compatible-belief ]]; then
    shift
    sha256sum --quiet -c compatible_belief_r1.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python compatible_belief_r1/act.py "$@" --compatible-belief
fi
if [[ "${1:-}" == --early-belief ]]; then
    shift
    sha256sum --quiet -c early_belief_r2.sha256
    export PYTHONPATH=$PYTHONPATH:$PWD
    exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python early_belief_r2/act.py "$@" --early-belief
fi
exec /home/fr/fr_xl1014/.conda/envs/SFgit/bin/python belief_act.py "$@" --pose-belief

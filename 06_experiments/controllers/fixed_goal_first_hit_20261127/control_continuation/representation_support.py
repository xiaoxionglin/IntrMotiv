"""Measure exact, out-of-episode state/action support, without reading outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np

from hpc_runs.first_hit_control.randomized_action_probe import state_codes
from hpc_runs.first_hit_control.replay_fit import episode_split
from hpc_runs.first_hit_control.support_analysis import certified_layout, file_hash


def coverage(features, action, train, test, actions):
    data = np.ascontiguousarray(features.reshape(len(action), -1))
    row_type = np.dtype((np.void, data.dtype.itemsize * data.shape[1]))
    _, ids = np.unique(data.view(row_type).reshape(-1), return_inverse=True)
    counts = np.zeros((int(ids.max()) + 1, actions), dtype=np.int32)
    np.add.at(counts, (ids[train], action[train]), 1)
    available = counts[ids[test]]
    return dict(distinct_training_states=int(np.count_nonzero(counts.sum(1))),
                distinct_test_states=int(np.unique(ids[test]).size),
                test_rows=len(test), observed_in_training=int((available.sum(1) > 0).sum()),
                every_action_at_least_once=int((available.min(1) >= 1).sum()),
                every_action_at_least_five_times=int((available.min(1) >= 5).sum()),
                prior_count_for_taken_action_nonzero=int((available[np.arange(len(test)), action[test]] > 0).sum()))


def run(root):
    meta = json.loads((root / "metadata.json").read_text())
    if file_hash(root / "replay.npz") != meta["dataset_sha256"]:
        raise ValueError("Replay differs from C05 certificate")
    layout, expanded, actions = certified_layout(meta)
    with np.load(root / "replay.npz") as raw:
        flag = raw["random_action"]
        original_train, test = episode_split(raw["episode_id"], 1 / 3, 99)
        train_mask = np.zeros(len(flag), bool)
        train_mask[original_train] = True
        train, test = np.flatnonzero(train_mask[flag]), np.flatnonzero(~train_mask[flag])
        core, action = raw["core"][flag], raw["action"][flag]
    original, detailed = state_codes(core, layout.goals, expanded)
    ca3_width = layout.goals * expanded
    trace = core[:, :ca3_width].reshape(-1, layout.goals, expanded)
    winners = np.where(trace.max(1) > 0, trace.argmax(1), layout.goals).astype(np.uint8)
    states = {"current_winner": original, "current_and_preceding_distinct": detailed,
              "all_slot_winners": winners, "exact_ca3_float32": core[:, :ca3_width],
              "exact_ca3_and_bypass_float32": core[:, :layout.goal_start]}
    return dict(schema="intrmotiv/c05-randomized-state-support/v1", dataset_sha256=meta["dataset_sha256"],
                training_random_decisions=len(train), held_out_random_decisions=len(test),
                split="whole episodes; fraction 1/3; seed 99; no successor or outcome data used",
                representations={name: coverage(features, action, train, test, actions)
                                 for name, features in states.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as stream:
        json.dump(run(args.replay), stream, indent=2)
        stream.write("\n")

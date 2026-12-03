"""Audit one-observation lookahead using matched uniform-action replay."""
import argparse
import json
from pathlib import Path

import numpy as np

from belief_lookahead import observation_backup, observation_kernel
from pose_belief import PoseBelief
from pose_support import pose_key, zone
from score import tapes
from score_belief_actions import observation_beliefs
from shared_turns import SharedTurns


def audit(root, panel, fallback):
    data = list(tapes(root))
    training = [tape for block, tape in data if block < 44]
    model = SharedTurns(training)
    localizer = PoseBelief(training, pose_key)
    transitions = model.extend_filter(localizer)
    emission = observation_kernel(localizer)
    commands = []
    for item in panel:
        targets = np.asarray([target["position"] for target in item["targets"]])
        for choice in (0, 1):
            flags = zone(model.position, targets, model.width, choice)
            _, values = model.solve_regions(flags, choice)
            q = model.action_values(values[-2])
            second = model.action_values(values[-3])
            commands.append((item["goal"], choice, targets, flags, q, second, values[-3]))

    results = []
    for block in range(44, 48):
        for tape_id, tape in enumerate(t for b, t in data if b == block):
            if tape_id % 2:
                continue
            logged = tape["actions"]
            rng = np.random.default_rng(140003 + 100 * block + tape_id)
            assert np.array_equal(logged, rng.integers(model.actions, size=len(logged)))
            belief = observation_beliefs(localizer, tape)[1].toarray()
            xy = tape["position"][:, :2]
            keys = pose_key(xy, tape["rotation"][:, 1], model.width)
            nodes = np.asarray([model.index.get(key, -1) for key in keys])
            row = dict(block=block, tape=tape_id, queries=0, changed=0, baseline_matches=0,
                       lookahead_matches=0, baseline_continuation=0., lookahead_continuation=0.)
            for goal, choice, targets, flags, q, second_q, final_value in commands:
                distance = np.linalg.norm(xy[:, None] - targets[None], axis=-1)
                use = (distance[:-2] > 200).all(axis=1)
                first = belief[:-1][use]
                active = flags == -1
                first_q = (first * active) @ q
                sensed_q = observation_backup(first, transitions, emission, flags, choice, second_q)
                next_q = (belief[1:][use] * active) @ second_q
                default = fallback[tape["state"][:-2][use], goal]
                next_default = fallback[tape["state"][1:-1][use], goal]
                next_action = np.where(next_q.max(axis=1) > 0, next_q.argmax(axis=1), next_default)
                choices = [np.where(v.max(axis=1) > 0, v.argmax(axis=1), default)
                           for v in (first_q, sensed_q)]
                target_hit = distance[1:-1, choice][use] <= 200
                rival_hit = distance[1:-1, 1 - choice][use] <= 200
                terminal = target_hit | rival_hit
                after = nodes[2:][use]
                continuation = np.where(after >= 0, final_value[after], 0.)
                continuation[distance[2:, choice][use] <= 200] = 1
                continuation[distance[2:, 1-choice][use] <= 200] = 0
                second_match = next_action == logged[1:][use]
                row["queries"] += int(use.sum())
                row["changed"] += int((choices[0] != choices[1]).sum())
                for name, selected in zip(("baseline", "lookahead"), choices, strict=True):
                    match = selected == logged[:-1][use]
                    pair = match & ~terminal & second_match
                    row[f"{name}_matches"] += int(pair.sum())
                    row[f"{name}_continuation"] += float(
                        model.actions * (match & target_hit).sum() +
                        model.actions ** 2 * continuation[pair].sum())
            results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("fallback", type=Path)
    args = parser.parse_args()
    with np.load(args.fallback) as fit:
        weights = fit["planned_action"]
    print(json.dumps(audit(args.archive, json.loads(args.panel.read_text()), weights), indent=2))

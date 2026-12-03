"""Audit shared turn effects in inference, planning, and their combination."""
import argparse
from copy import copy
import json
from pathlib import Path

import numpy as np

from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key, zone
from score import tapes
from score_belief_actions import metrics, observation_beliefs
from shared_turns import SharedTurns


def run(archive, panel, fallback):
    data = list(tapes(archive))
    reference = [tape for block, tape in data if block < 44]
    plans = {"original": PoseModel(reference), "turns": SharedTurns(reference)}
    original = PoseBelief(reference, pose_key)
    augmented = copy(original)
    augmented.transitions = plans["turns"].extend_filter(original)
    filters = {"original": original, "turns": augmented}
    solutions = {}
    for item in panel:
        targets = np.asarray([target["position"] for target in item["targets"]])
        for choice in (0, 1):
            active = (zone(plans["original"].position, targets, 100, choice) == -1)[:, None]
            q = {}
            for name, plan in plans.items():
                _, values = plan.solve(targets, choice)
                q[name] = active * plan.action_values(values[-2])
            solutions[item["goal"], choice] = targets, q

    localization, actions = [], []
    for block, tape in data:
        if block < 44:
            continue
        beliefs = {name: observation_beliefs(localizer, tape)[1] for name, localizer in filters.items()}
        xy, yaw = tape["position"][:-1, :2], tape["rotation"][:-1, 1]
        known = np.asarray([original.index.get(key, -1) for key in pose_key(xy, yaw, 100)])
        by_filter = {}
        for name, belief in beliefs.items():
            state = np.asarray(belief.argmax(axis=1)).ravel()
            estimate = original.keys[state]
            close = np.linalg.norm(estimate[:, :2] * 100 - xy, axis=1) <= 100
            heading = np.abs((estimate[:, 2] * 15 - yaw + 180) % 360 - 180) <= 20
            by_filter[name] = dict(exact=int((state == known).sum()), near=int((close & heading).sum()))
        localization.append(dict(block=block, queries=len(known), results=by_filter))
        for (goal, choice), (targets, q) in solutions.items():
            outside = (np.linalg.norm(xy[:, None] - targets[None], axis=-1) > 200).all(axis=1)
            use = outside & (known >= 0)
            truth = q["original"][known[use]]
            default = fallback[tape["state"][:-1][use], goal]
            scores = {f"{filter_name}/{plan_name}": metrics(belief[use] @ values, truth, default)
                      for filter_name, belief in beliefs.items() for plan_name, values in q.items()}
            actions.append(dict(block=block, goal=goal, choice=choice, results=scores))
    return dict(localization=localization, actions=actions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("fallback", type=Path)
    args = parser.parse_args()
    with np.load(args.fallback) as fit:
        weights = fit["planned_action"]
    result = run(args.archive, json.loads(args.panel.read_text()), weights)
    print(json.dumps(result, indent=2))

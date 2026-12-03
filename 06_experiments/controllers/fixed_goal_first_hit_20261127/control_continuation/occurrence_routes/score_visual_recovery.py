"""Audit visual recovery and whether known-pose action ties survive belief averaging."""
import argparse
import json
from pathlib import Path

import numpy as np

from pose_belief import PoseBelief
from pose_control import PoseModel, earliest_maximizer
from pose_support import pose_key, zone
from score import tapes
from score_belief_actions import metrics, observation_beliefs


def action_ties(probability, moment):
    best = probability.max(axis=1, keepdims=True)
    supported = best[:, 0] > 0
    original = probability.argmax(axis=1)
    earlier = earliest_maximizer(probability, moment)
    tied = (probability == best).sum(axis=1) > 1
    return dict(supported=int(supported.sum()), tied=int((supported & tied).sum()),
                changed=int((supported & (earlier != original)).sum()))


def run(archive, panel, fallback):
    data = list(tapes(archive))
    reference = [tape for block, tape in data if block < 44]
    model = PoseModel(reference)
    localizer = PoseBelief(reference, pose_key)
    assert model.index == localizer.index
    solutions = {}
    for item in panel:
        points = np.asarray([target["position"] for target in item["targets"]])
        for choice in (0, 1):
            policy, probability = model.solve(points, choice)
            _, moments = model.arrival_moments(policy, probability, prefer_early=True)
            active = (zone(model.position, points, model.width, choice) == -1)[:, None]
            q = model.action_values(probability[-2]) * active
            time = model.action_values(probability[-2] + moments[-2]) * active
            solutions[item["goal"], choice] = points, q, time

    localization, actions = [], []
    for block, tape in data:
        if block < 44:
            continue
        names = ("framewise", "filtered", "compatible")
        beliefs = dict(zip(names, observation_beliefs(localizer, tape, recovery=True), strict=True))
        position = tape["position"][:-1, :2]
        yaw = tape["rotation"][:-1, 1]
        known = np.asarray([model.index.get(key, -1) for key in pose_key(position, yaw, model.width)])
        accuracy = {}
        for name, belief in beliefs.items():
            state = np.asarray(belief.argmax(axis=1)).ravel()
            estimated = localizer.keys[state]
            close = np.linalg.norm(estimated[:, :2] * model.width - position, axis=1) <= 100
            heading = np.abs((estimated[:, 2] * 15 - yaw + 180) % 360 - 180) <= 20
            accuracy[name] = dict(exact=int((state == known).sum()), near=int((close & heading).sum()))
        localization.append(dict(block=block, queries=len(known), results=accuracy))

        for (goal, choice), (points, probability, moment) in solutions.items():
            outside = (np.linalg.norm(position[:, None] - points[None], axis=-1) > 200).all(axis=1)
            use = outside & (known >= 0)
            truth = probability[known[use]]
            relevant = truth.max(axis=1) > 0
            fixed_action = fallback[tape["state"][:-1][use], goal]
            estimates = {}
            for name, belief in beliefs.items():
                estimate = belief[use] @ probability
                estimate_time = belief[use] @ moment
                estimates[name] = dict(
                    **metrics(estimate, truth, fixed_action),
                    **action_ties(estimate[relevant], estimate_time[relevant]),
                )
            estimates["known_pose"] = action_ties(truth[relevant], moment[known[use]][relevant])
            actions.append(dict(block=block, goal=goal, choice=choice, results=estimates))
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

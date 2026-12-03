"""Audit whether transition outcome labels calibrate first physical entry."""
import argparse
import json
from pathlib import Path

import numpy as np

from arrival_events import ArrivalEvents, labels
from pose_control import PoseModel
from pose_support import pose_key
from score import tapes


def summarize_event(probability, target):
    return dict(observed=int((target == 0).sum()), rival=int((target == 1).sum()),
                predicted_target=float(probability[:, 0].sum()),
                predicted_rival=float(probability[:, 1].sum()),
                target_brier_sum=float(np.square(probability[:, 0] - (target == 0)).sum()),
                rival_brier_sum=float(np.square(probability[:, 1] - (target == 1)).sum()))


def audit(root, panel):
    data = list(tapes(root))
    train = [tape for block, tape in data if block < 44]
    base = PoseModel(train)
    event = ArrivalEvents(base, train)
    queries = []
    for block, tape in data:
        if block < 44:
            continue
        nodes = np.array([base.index.get(key, -1) for key in
                          pose_key(tape["position"][:-1], tape["rotation"][:-1, 1], base.width)])
        queries.append((block, tape["position"], tape["actions"], nodes))
    rows = []
    for item in panel:
        goal = item["goal"]
        points = [target["position"] for target in item["targets"]]
        graph, sinks = event.graph(points)
        for choice in (0, 1):
            flags = base.goal_regions(points, choice)
            first = (choice, 1 - choice)
            direct_cell = np.stack([base.action_values(flags == c) for c in first], axis=-1)
            direct_event = np.stack([graph.action_values(sinks == c) for c in first], axis=-1)
            base_policy, _ = base.solve_regions(flags, choice, arrival_slack=True)
            event_policy, _ = graph.solve_regions(sinks, choice, arrival_slack=True)
            for block, arrival, actions, nodes in queries:
                actual = labels(arrival, points)
                origin = (actual[:-1] < 0) & (nodes >= 0)
                guard = nodes[origin]
                logged = actions[origin]
                supported = graph.counts[guard * base.actions + logged] > 0
                physical = actual[1:][origin][supported]
                # Score target and rival relative to the issued command.
                observed = np.where(physical < 0, -1, (physical != choice).astype(int))
                recorded_nodes, recorded_actions = guard[supported], logged[supported]
                old, new = base_policy[-1, guard], event_policy[-1, guard]
                shared_plan = (old >= 0) & (new >= 0)
                rows.append(dict(block=block, goal=goal, choice=choice, known_origin=len(guard),
                                 shared_row=int(supported.sum()), old_plan=int((old >= 0).sum()),
                                 new_plan=int((new >= 0).sum()),
                                 new_on_old_terminal=int(((flags[guard] >= 0) & (new >= 0)).sum()),
                                 different_choices=int(((new != old) & shared_plan).sum()),
                                 old=summarize_event(direct_cell[recorded_nodes, recorded_actions], observed),
                                 new=summarize_event(direct_event[recorded_nodes, recorded_actions], observed)))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    panel = json.loads((args.archive / "physical_panel.json").read_text())
    print(json.dumps(audit(args.archive, panel), indent=2))

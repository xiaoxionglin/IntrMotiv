"""Audit visual graph state and command grounding with held-out native tapes."""
import argparse
import json
from pathlib import Path

import numpy as np

from label_projection import lookup
from score import entry_indices, tapes
from visual_graph import VisualGraph, normalized_rows, prototype_prefix

SIZES = (128, 512, 1024)


def select_views(data, panel):
    entries = []
    for block, tape in data:
        i = entry_indices(tape["winner"])
        fields = {k: tape[k][i] for k in ("position", "sensor", "logits", "winner", "projection_input")}
        entries.append(dict(block=np.full(len(i), block), **fields))
    records = {k: np.concatenate([r[k] for r in entries]) for k in entries[0]}
    for item in panel:
        g, targets = item["goal"], item["targets"]
        eligible = records["winner"] == g
        candidates = {k: v[eligible] for k, v in records.items()}
        chosen = [lookup(candidates, t) for t in targets]
        yield g, candidates["projection_input"][chosen], [t["position"] for t in targets]


def close(xy, yaw, reference_xy, reference_yaw):
    dist = np.linalg.norm(xy - reference_xy, axis=1)
    angle = np.abs((yaw - reference_yaw + 180) % 360 - 180)
    return (dist <= 100) & (angle <= 20)


def run(root, panel):
    data = list(tapes(root))
    training = [t for block, t in data if block < 44]
    probe = [t for block, t in data if block >= 44]
    visuals = np.concatenate([t["projection_input"][:-1] for t in training]).astype(np.float32)
    prototypes = prototype_prefix(visuals, max(SIZES))
    ref_xy = np.concatenate([t["position"][:-1, :2] for t in training])
    ref_yaw = np.concatenate([t["rotation"][:-1, 1] for t in training])
    ref_feature = normalized_rows(visuals)
    # The prototypes are exact archive observations. Keep the matching pose
    # only in this external audit, never in the graph model.
    exemplar = (prototypes @ ref_feature.T).argmax(axis=1)
    commands = list(select_views(data, panel))
    outputs = []
    for size in SIZES:
        model = VisualGraph(training, prototypes[:size])
        row = dict(size=size, queries=0, similar=0, close=0, known_action=0, observed_successor=0,
                   commands=[])
        pairs = set(zip(model.origins, model.actions))
        triples = set(zip(model.origins, model.actions, model.successors))
        heldout = []
        for tape in probe:
            states, similarity = model.assign(tape["projection_input"])
            origins, successors = states[:-1], states[1:]
            r = exemplar[origins]
            xy, yaw = tape["position"][:-1, :2], tape["rotation"][:-1, 1]
            row["queries"] += len(origins)
            row["similar"] += int(np.count_nonzero(similarity[:-1] >= .9))
            row["close"] += int(close(xy, yaw, ref_xy[r], ref_yaw[r]).sum())
            row["known_action"] += sum((s, a) in pairs for s, a in zip(origins, tape["actions"]))
            row["observed_successor"] += sum((s, a, dest) in triples for s, a, dest in
                                             zip(origins, tape["actions"], successors))
            heldout.append((origins, xy))
        for goal, visual, centers in commands:
            ids, _ = model.assign(visual)
            for choice in (0, 1):
                command = dict(goal=goal, choice=choice, merged=bool(ids[0] == ids[1]),
                               assigned=0, local=0, supported=0)
                table = model.solve(visual, choice)
                for states, pos in heldout:
                    near = np.linalg.norm(pos - centers[choice], axis=1) <= 200
                    selected = states == ids[choice]
                    command["assigned"] += int(selected.sum())
                    command["local"] += int((selected & near).sum())
                    if table is not None:
                        command["supported"] += int(((table[-1, states] >= 0) & ~near).sum())
                row["commands"].append(command)
        outputs.append(row)
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("panel", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, json.loads(args.panel.read_text())), indent=2))

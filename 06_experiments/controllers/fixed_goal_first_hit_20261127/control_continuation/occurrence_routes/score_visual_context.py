"""Audit whether recent observations or actions resolve visual-state aliasing."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from pose_belief import normalized_rows
from score import tapes
from visual_context import ConditionalTransitions, MODES, context_keys
from visual_graph import VisualGraph, prototype_prefix


def build(training, states, mode):
    transitions = ConditionalTransitions()
    references = defaultdict(list)
    offset = 0
    for tape_id, (tape, state) in enumerate(zip(training, states, strict=True)):
        keys = context_keys(state, tape["actions"], mode)
        for t, action in enumerate(tape["actions"]):
            references[keys[t]].append(offset)
            transitions.observe(keys[t], action, state[t + 1], tape_id)
            offset += 1
    return references, transitions


def largest_mass(counter, outcome):
    maximum = max(counter.values())
    if counter[outcome] != maximum:
        return 0.
    return 1 / sum(v == maximum for v in counter.values())


def run(root, size=512):
    data = list(tapes(root))
    training = [t for block, t in data if block < 44]
    probe = [t for block, t in data if block >= 44]
    ref_view = normalized_rows(np.concatenate([t["projection_input"][:-1] for t in training]).astype(np.float32))
    ref_xy = np.concatenate([t["position"][:-1, :2] for t in training])
    ref_yaw = np.concatenate([t["rotation"][:-1, 1] for t in training])
    model = VisualGraph(training, prototype_prefix(ref_view, size))
    ref_state = [model.assign(t["projection_input"])[0] for t in training]
    sources = {m: build(training, ref_state, m) for m in MODES}
    result = []
    for tape_id, tape in enumerate(probe):
        states, _ = model.assign(tape["projection_input"])
        actions = tape["actions"]
        contexts = {mode: context_keys(states, actions, mode) for mode in MODES}
        metrics = {m: dict(queries=len(actions), context_known=0, close=0, transition_known=0,
                           successor_mass=0., modal_successor=0., fallback=0) for m in MODES}
        views = normalized_rows(tape["projection_input"][:-1].astype(np.float32))
        for t, action in enumerate(actions):
            base_key = contexts["visual"][t]
            base_refs, base_model = sources["visual"]
            for mode in MODES:
                row = metrics[mode]
                refs, transition = sources[mode]
                key = contexts[mode][t]
                candidates = refs.get(key)
                if candidates:
                    row["context_known"] += 1
                else:
                    candidates = base_refs[base_key]
                closest = candidates[np.argmax(ref_view[candidates] @ views[t])]
                delta_yaw = abs((ref_yaw[closest] - tape["rotation"][t, 1] + 180) % 360 - 180)
                gap = np.linalg.norm(ref_xy[closest] - tape["position"][t, :2])
                row["close"] += int(delta_yaw <= 20 and gap <= 100)
                probability = transition.distribution(key, action, min_tapes=2 if mode != "visual" else 1)
                if probability:
                    row["transition_known"] += 1
                elif mode != "visual":
                    row["fallback"] += 1
                    probability = base_model.distribution(base_key, action)
                if probability:
                    target = int(states[t + 1])
                    row["successor_mass"] += probability[target] / sum(probability.values())
                    row["modal_successor"] += largest_mass(probability, target)
        result.append(dict(tape=tape_id, results=metrics))
    return dict(prototypes=size, tapes=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.bank), indent=2))

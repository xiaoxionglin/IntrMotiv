"""Execute matched commands at a two-step fork with two aliased approaches."""

import json
from itertools import product
from pathlib import Path
import sys

import numpy as np

from pack import block_scaling, transform

HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent / "ordered_routes"), str(HERE.parent / "route_memory")])
from order import OrderedRoutes


CASES = ("stable", "independent", "reversed")


def observation(depth, cue, at_fork):
    if at_fork:
        # DG2 wins for either approach. Only the two negative logits exchange.
        logits = np.array([-2.0 + cue, -2.0 - cue, 1.0])
    else:
        logits = np.array([-2.0, -2.0, -1.0])
    winner = int(logits.argmax()) if logits.max() > 0 else 3
    return [depth], logits, winner


def explore():
    observations, actions, successors, ends = [], [], [], []
    for approach, turn, depth in product(range(2), range(2), [0., 2.]):
        cue = 2 * approach - 1
        observations.extend([observation(depth, cue, True), observation(depth, 0, False)])
        actions.extend([turn, 2])
        successors.extend([3, approach ^ turn])
        ends.extend([False, True])
    return observations, np.array(actions), np.array(successors), np.array(ends)


class Lookup:
    def __init__(self, bank, mode):
        observations, actions, successors, ends = bank
        self.mode = mode
        depths, logits, states = map(np.array, zip(*observations))
        active, center, scale = block_scaling(depths)
        visual = self.visual(logits)
        vactive, vcenter, vscale = block_scaling(visual)
        self.key = dict(mode=mode, active=active, center=center, scale=scale,
                        visual_active=vactive, visual_center=vcenter, visual_scale=vscale)
        features = transform(depths, visual, self.key)
        self.actor = OrderedRoutes(features, states, actions, successors, ends, goals=3)

    def visual(self, logits):
        return np.maximum(logits, 0) if self.mode == "rectified" else logits

    def execute(self, depth, cue, approach, command):
        self.actor.begin()
        branch = None
        for t in range(2):
            sensor, logits, state = observation(depth, cue, at_fork=branch is None)
            key = transform(sensor, self.visual(logits), self.key)
            action = self.actor.choose(key, state, state, command, 2 - t, fallback=2)
            if branch is None:
                if action in (0, 1):
                    branch = approach ^ action
            elif action == 2:
                return branch
        return None


def evaluate(actor, association, blind):
    hits, eligible, signed = 0, 0, 0
    by_goal = [0, 0]
    for approach, nuisance, depth in product(range(2), range(2), [0.2, 1.8]):
        cue_state = {"stable": approach, "independent": nuisance, "reversed": 1 - approach}[association]
        # Test observations differ from every discovery fork in both depth and logits.
        cue = (2 * cue_state - 1) * (0.85 + 0.1 * nuisance)
        outcomes = [actor.execute(depth, cue, approach, 0 if blind else g) for g in range(2)]
        for g in range(2):
            hit = outcomes[g] == g
            hits += hit
            by_goal[g] += hit
            signed += int(hit) - int(outcomes[1 - g] == g)
            eligible += 1
    return dict(arrivals=hits, requests=eligible, by_goal=by_goal, order=signed / eligible)


def run():
    bank = explore()
    output = {}
    for name in ("bypass", "rectified", "visual", "blind_visual"):
        actor = Lookup(bank, "raw" if name in ("visual", "blind_visual") else name)
        output[name] = {case: evaluate(actor, case, blind=name == "blind_visual") for case in CASES}
    assert [r["arrivals"] for r in output["visual"].values()] == [16, 8, 0]
    assert [r["order"] for r in output["visual"].values()] == [1, 0, -1]
    for name in ("bypass", "rectified", "blind_visual"):
        assert all(r["arrivals"] == 8 and r["order"] == 0 for r in output[name].values())
    return dict(discovery_tapes=8, discovery_transitions=16, horizon=2, controllers=output)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

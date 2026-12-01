"""Issue paired commands at a fork after both agents have executed the same motor approach."""

import json
from itertools import product
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.extend([str(HERE.parent / folder) for folder in ("ordered_routes", "route_memory")])
from context import ContextRoutes
from order import OrderedRoutes


GOALS = 10
ADVANCE = 2
WARMUP = 9  # Never visited; both controllers choose their identical forward fallback.


def observations(cue):
    """The last two (current winner, previous distinct winner) codes coincide across cues."""
    previous = GOALS
    for winner in (5 + cue, 2, 3, 4):
        yield winner, winner * (GOALS + 1) + previous
        previous = winner


def bank(scenario):
    # Each stable context occurs on two separate tapes, exploring both fork turns.
    tapes = [(approach, approach, turn) for approach, turn in product(range(2), repeat=2)]
    if scenario == "misleading_singleton":
        # One tape supports each nuisance cue. Neither cue recurs in another episode.
        tapes.extend([(0, 2, 0), (1, 3, 0)])
    features, states, actions, next_winners, terminal = [], [], [], [], []
    for approach, cue, turn in tapes:
        view = 0 if scenario == "informative" else approach
        path = list(observations(cue))
        features.extend([[view]] * len(path))
        states.extend(s for _, s in path)
        actions.extend([ADVANCE] * 3 + [turn])
        next_winners.extend([w for w, _ in path[1:]] + [approach ^ turn])
        terminal.extend([False, False, False, True])
    return tuple(map(np.array, (features, states, actions, next_winners, terminal)))


def episode(actor, scenario, approach, command):
    cue = approach if scenario == "informative" else 1 - approach
    if scenario == "misleading_singleton":
        cue += 2
    view = 0 if scenario == "informative" else approach
    actor.begin()
    path = list(observations(cue))
    for t, (winner, state) in enumerate(path):
        goal = command if t == len(path) - 1 else WARMUP
        action = actor.choose(np.array([view]), state, winner, goal, len(path) - t, ADVANCE)
        if t < len(path) - 1 and action != ADVANCE:
            raise AssertionError("Agent departed from the registered common motor approach")
    if action not in (0, 1):
        raise AssertionError("Neither recorded fork turn was retrieved")
    return approach ^ action


def score(actor, scenario, blind=False):
    paths = [[episode(actor, scenario, approach, 0 if blind else g) for g in range(2)]
             for approach in range(2)]
    hits = sum(out[g] == g for out in paths for g in range(2))
    # The program stops on the first goal observed after the turn; exactly one is visited.
    order = sum(int(out[g] == g) - int(out[1 - g] == g) for out in paths for g in range(2)) / 4
    return dict(arrivals=hits, requests=4, order=order, first_goal_by_start_and_command=paths)


def run():
    result = {}
    for case in ("informative", "misleading_singleton", "misleading_repeated"):
        data = bank(case)
        edge = OrderedRoutes(*data, GOALS)
        history = ContextRoutes(*data, GOALS, max_history=4)
        result[case] = dict(tapes=int(data[-1].sum()), decisions=len(data[-1]),
                            one_edge=score(edge, case), longer=score(history, case),
                            blind=score(history, case, blind=True))
    expected = {"informative": (2, 4), "misleading_singleton": (4, 4), "misleading_repeated": (4, 0)}
    for case, (edge_hits, long_hits) in expected.items():
        out = result[case]
        for mode, hits in (("one_edge", edge_hits), ("longer", long_hits), ("blind", 2)):
            assert out[mode]["arrivals"] == hits, (case, mode, out[mode])
            assert out[mode]["order"] == hits / 2 - 1
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

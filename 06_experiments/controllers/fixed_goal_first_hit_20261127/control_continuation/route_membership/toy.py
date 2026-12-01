"""A two-turn motor mapping whose midroute observation can be informative or misleading."""

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent
sys.path.extend([str(SHARED / name) for name in ("ordered_routes", "route_memory", "approach_belief")])
from membership import MembershipBlindRoutes, MembershipRoutes
from order import OrderedRoutes


GOALS = 4
FORWARD = 2
START = 2 * (GOALS + 1) + GOALS
FORK = 3 * (GOALS + 1) + 2


def bank():
    # Exactly 32 exploration origins for each motor mapping at the fork. Both turns
    # were explored equally often. The two compressed states and first action coincide.
    features, states, actions, winners, terminal = [], [], [], [], []
    for mapping in (0, 1):
        for tape in range(32):
            turn = tape % 2
            features.extend([[mapping], [mapping]])
            states.extend([START, FORK])
            actions.extend([FORWARD, turn])
            winners.extend([3, mapping ^ turn])
            terminal.extend([False, True])
    return tuple(map(np.array, (features, states, actions, winners, terminal)))


def load_blind_class():
    # The canonical blind class lives beside its HPC entry point, which imports
    # the shared worker under its staged name. Load those same bytes in a checkout.
    if "native" not in sys.modules and importlib.util.find_spec("native") is None:
        spec = importlib.util.spec_from_file_location("native", SHARED / "route_memory/worker.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[spec.name] = module
    from expanded import BlindRoutes
    return BlindRoutes


def score(actor, condition):
    paths, checked, outside, changes = [], 0, 0, 0
    for mapping in (0, 1):
        actual = []
        for command in (0, 1):
            actor.begin()
            start_view = 1 - mapping if condition == "informative_drift" else mapping
            fork_view = 1 - mapping if condition == "transient_nuisance" else mapping
            first = actor.choose(np.array([start_view]), START, 2, command, 2, FORWARD)
            turn = actor.choose(np.array([fork_view]), FORK, 3, command, 1, FORWARD)
            assert first == FORWARD and turn in (0, 1)
            actual.append(mapping ^ turn)
            if isinstance(actor, MembershipRoutes):
                stats = actor.stats()
                checked += stats["continuation_checks"]
                outside += stats["outside_radius"]
                changes += stats["changed_action"]
        paths.append(actual)
    hits = sum(out[g] == g for out in paths for g in (0, 1))
    order = sum(int(out[g] == g) - int(out[1 - g] == g) for out in paths for g in (0, 1)) / 4
    result = dict(arrivals=hits, requests=4, order=order, first_goal_by_start_and_command=paths)
    if isinstance(actor, MembershipRoutes):
        result.update(continuation_checks=checked, outside_radius=outside, changed_action=changes)
    return result


def run():
    BlindRoutes = load_blind_class()
    data = bank()
    modal = np.full((GOALS + 1) ** 2, FORWARD, dtype=np.int16)
    controllers = dict(ordered=OrderedRoutes(*data, GOALS), membership=MembershipRoutes(*data, GOALS),
                       blind=BlindRoutes(*data, GOALS, modal=modal),
                       membership_blind=MembershipBlindRoutes(*data, GOALS, modal=modal))
    results = {case: {name: score(actor, case) for name, actor in controllers.items()}
               for case in ("stable", "informative_drift", "transient_nuisance")}
    for case, (old, new) in {"stable": (4, 4), "informative_drift": (0, 4), "transient_nuisance": (4, 0)}.items():
        for mode, hits in (("ordered", old), ("membership", new), ("blind", 2), ("membership_blind", 2)):
            row = results[case][mode]
            assert row["arrivals"] == hits and row["order"] == hits / 2 - 1
        row = results[case]["membership"]
        assert row["continuation_checks"] == 4
        assert row["outside_radius"] == row["changed_action"] == (0 if case == "stable" else 4)
    return dict(tapes=64, transitions=len(data[0]), neighbors=32, results=results)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))

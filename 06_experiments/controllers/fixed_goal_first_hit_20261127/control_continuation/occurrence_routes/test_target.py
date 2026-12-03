"""The same route worker can address a later occurrence of a repeated DG."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from target import sensory_matches, with_occurrence


def test_repeated_dg_can_be_requested_at_a_different_successor():
    source = Path(__file__).resolve().parents[1] / "route_memory/policy.py"
    spec = spec_from_file_location("route_policy", source)
    policy = module_from_spec(spec)
    spec.loader.exec_module(policy)
    successor = np.array([0, 1, 0, 1, 0])
    terminal = np.array([False, False, False, True, True])
    feature = np.array([[0.], [1.], [4.], [3.], [4.]])
    times = policy.future_hits(successor, terminal, 2)
    assert times[:, 0].tolist() == [1, 2, 1, 0, 1]
    matches = sensory_matches(feature, np.array([4.]), 0.1)
    target = with_occurrence(times, successor, terminal, 0, matches, policy.future_hits)
    assert target[:, 0].tolist() == [3, 2, 1, 0, 1]
    assert np.array_equal(target[:, 1], times[:, 1])


def test_occurrence_request_reverses_the_worker_choice_at_the_same_start():
    source = Path(__file__).resolve().parents[1] / "route_memory/policy.py"
    spec = spec_from_file_location("route_policy", source)
    policy = module_from_spec(spec)
    spec.loader.exec_module(policy)
    # Both one-step tapes start at the same observed origin and reach DG0.
    # Action 0 reaches the west occurrence and action 1 reaches the east.
    observations = np.array([[0.], [0.]])
    winners = np.array([0, 0])
    boundaries = np.array([True, True])
    worker = policy.RouteLibrary(observations, np.array([1, 1]), np.array([0, 1]),
                                 winners, boundaries, goals=2)
    identity = worker.times
    endpoint_observations = np.array([[-3.], [3.]])
    chosen = []
    for exemplar in endpoint_observations:
        worker.begin()
        matches = sensory_matches(endpoint_observations, exemplar, 0.1)
        worker.times = with_occurrence(identity, winners, boundaries, 0, matches, policy.future_hits)
        chosen.append(worker.choose(np.array([0.]), state=1, winner=1, goal=0, remaining=1, fallback=4))
    assert chosen == [0, 1]

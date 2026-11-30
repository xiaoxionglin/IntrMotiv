"""Exact enumeration of a two-decision intervention, including missing-by-design overrides."""

import numpy as np

from estimate import paired_terms


def fork(blind=False):
    # Each recorded first action is uniform. Twenty percent of second actions are random.
    data = np.array(
        [
            (lane, flag_index, turn)
            for lane in (0, 1)
            for flag_index in range(5)
            for turn in (0, 1)
        ]
    )
    first, flag_index, second = data.T
    is_random = flag_index == 0
    # The behavior action on the remaining 80% always goes left.
    second = np.where(is_random, second, 0)
    size = len(first)
    first_policy = np.tile([0, 1], (size, 1))
    second_policy = np.stack([first, 1 - first], axis=1)
    if blind:
        first_policy[:, 1] = first_policy[:, 0]
        second_policy[:, 1] = second_policy[:, 0]
    # The first action selects a lane, then the correct turn for A depends on the observed lane.
    nongoal = np.full(size, 2)
    return paired_terms(
        nongoal,
        nongoal,
        first ^ second,
        first_policy,
        second_policy,
        first,
        second,
        is_random,
        np.ones(size, bool),
        2,
        0.2,
    )


def test_exact_two_step_dynamic_policy_and_second_choice():
    result = fork()
    for key in ("incremental", "cumulative", "second_choice_given_first_target"):
        own, rival = result[key]
        assert own.sum() / result["eligible"].sum() == 1
        assert rival.sum() == 0
    assert result["first"][0].sum() == result["first"][1].sum() == 0
    assert result["eligible"].sum() == 40


def test_goal_blind_choices_cancel_for_all_origins():
    result = fork(blind=True)
    for key in (
        "first",
        "incremental",
        "cumulative",
        "second_choice_given_first_target",
    ):
        own, rival = result[key]
        np.testing.assert_array_equal(own, rival)


def test_a_resolved_first_step_or_a_terminal_has_zero_second_contribution():
    nongoal = np.array([2, 2])
    # Origin 0 already had target 0 at t=1. Origin 1 had no landmark at termination.
    result = paired_terms(
        nongoal,
        np.array([0, 2]),
        np.array([1, 1]),
        np.array([[0, 1], [0, 1]]),
        np.array([[0, 1], [0, 1]]),
        np.array([0, 1]),
        np.array([1, 1]),
        np.array([True, False]),
        np.array([True, False]),
        2,
        0.2,
    )
    assert result["eligible"].sum() == 4
    for arm in result["incremental"]:
        assert not arm.any()
    for actual, first in zip(result["cumulative"], result["first"]):
        np.testing.assert_array_equal(actual, first)

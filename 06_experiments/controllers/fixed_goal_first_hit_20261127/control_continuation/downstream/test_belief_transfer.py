from collections import Counter

import pytest

from belief_transfer import HORIZON, TEST, TRAIN, blind_commands, reset_seeds
from score_belief_transfer import validate_trial


def test_blind_schedule_balanced_and_resets_disjoint():
    a = blind_commands(1)
    assert Counter(a[:TRAIN]) == {i: TRAIN // 16 for i in range(16)}
    assert Counter(a[TRAIN:]) == {i: TEST // 16 for i in range(16)}
    assert set(reset_seeds(1)).isdisjoint(reset_seeds(2))
    assert not all(a == blind_commands(2))


def test_pickup_only_credits_first_episode_and_budget_is_fixed():
    row = dict(first_end=2, first_hit=None, raw_scores=[0, 10], actions=[0] * HORIZON,
               trajectory=[[0, 0]] * 2, winners=[0] * 2, graph_fallback=[False] * 2)
    validate_trial(row)
    with pytest.raises(AssertionError):
        validate_trial(dict(row, first_hit=3))
    with pytest.raises(AssertionError):
        validate_trial(dict(row, actions=[0] * 2))
    validate_trial(dict(row, first_hit=2, raw_scores=[10]))

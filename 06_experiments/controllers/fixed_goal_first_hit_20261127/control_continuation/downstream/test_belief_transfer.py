from collections import Counter

import pytest

from belief_transfer import HORIZON, TEST, TRAIN, blind_commands, replay_manager, reset_seeds
from experiment import Manager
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


@pytest.mark.parametrize("cut", [11, 64, TRAIN, TRAIN + 9])
def test_manager_checkpoint_reconstructs_training_and_evaluation_rng(cut):
    seeds = reset_seeds(1)
    original = Manager(1)

    def run(manager, lo, hi):
        rows = []
        for i in range(lo, hi):
            training = i < TRAIN
            goal = manager.choose(training)
            hit = (i + goal) % 13 == 0
            if training:
                manager.update(goal, hit)
            rows.append(dict(reset_seed=seeds[i], training=training, goal=goal, first_hit=3 if hit else None))
        return rows

    prefix = run(original, 0, cut)
    resumed = Manager(1)
    replay_manager(resumed, prefix, seeds)
    assert run(resumed, cut, len(seeds)) == run(original, cut, len(seeds))
    assert resumed.rng.bit_generator.state == original.rng.bit_generator.state

import numpy as np
import pytest

from previous_motor_probe import condition, evaluate_panel, previous_actions, toy


def test_previous_action_uses_neighboring_factual_row_and_resets():
    a = np.array([2, 1, 4, 3, 0])
    eps = np.array([0, 0, 0, 1, 1])
    step = np.array([0, 1, 2, 0, 1])
    done = np.array([False, False, True, False, True])
    previous = previous_actions(a, eps, step, done, 5)
    assert previous.tolist() == [5, 2, 1, 5, 3]
    assert previous[[0, 2, 3]].tolist() == [5, 1, 5]
    with pytest.raises(ValueError):
        previous_actions(a, eps, step+1, done, 5)


def test_no_unobserved_action_cell_claims_support():
    base = np.array([[[.2,.8], [.3,.7]]])
    ctx, supported, _ = condition(base, [0,0,0], [0,0,1], [0,1,1], [0,1,1], 3)
    assert supported.tolist() == [[True,False,False]]
    np.testing.assert_array_equal(ctx[0,0], np.eye(2))
    np.testing.assert_array_equal(ctx[0,1:], np.repeat(base,2,axis=0))


def test_pure_context_gain_leaves_rank_steering_and_action_improvement_zero():
    # Both interventions are equally likely within an origin. Hidden context shifts both identically.
    action = np.tile([0,1],4)
    outcomes = np.repeat([0,1],4)
    n = len(action)
    base = np.broadcast_to([.5,.5,0], (n,2,3)).copy()
    extended = np.repeat(np.eye(3)[outcomes][:,None,:], 2, axis=1)
    outputs = evaluate_panel(base, extended, np.full(n,2), outcomes, action, outcomes,
                             np.repeat([0,1],4), np.full(n,.5), np.ones(n,bool))
    assert outputs["brier"]["improvement"]["mean"] == .5
    assert outputs["brier"]["action_contrast_improvement"]["mean"] == 0
    assert outputs["steering"]["paired_change"]["delta"] == 0
    assert outputs["changed_actions"] == 0


def test_matched_geomem_fork_needs_informative_previous_action():
    forks = toy()["corridor_length"]
    assert forks["4"]["last_motor_actions"] == [2]
    assert forks["1"]["last_motor_actions"] == [0,1]
    for length, selectivity in [("4", 0), ("1", .7)]:
        assert forks[length]["scores"]["base"]["selectivity"] == 0
        assert forks[length]["scores"]["previous"]["selectivity"] == pytest.approx(selectivity)

import numpy as np

from score_belief_actions import metrics


def test_regret_uses_true_state_action_values_and_fixed_fallback():
    truth = np.array([[.9, .4], [.6, .2], [0., 0.]])
    estimate = np.array([[0., .5], [0., 0.], [1., 0.]])
    counts = metrics(estimate, truth, np.array([0, 0, 0]))
    assert counts == dict(queries=2, optimal=1, zero_value=0, fallback=1, total_regret=.5)

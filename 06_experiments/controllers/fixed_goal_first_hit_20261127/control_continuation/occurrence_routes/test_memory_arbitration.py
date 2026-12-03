import numpy as np

from memory_arbitration import robust_action


def test_regret_can_choose_a_compromise_preferred_by_neither_model():
    first = np.array([.9, .8, .2])
    second = np.array([.3, .7, .8])
    assert robust_action(first, second, 0) == 1
    assert robust_action(first + .04, second - .1, 0) == 1


def test_agreement_tie_and_missing_support_keep_expected_actions():
    first = np.array([[.9, .8], [.4, .9], [0., 0.], [0., 0.]])
    second = np.array([[.7, .5], [.9, .4], [0., 0.], [.2, .8]])
    np.testing.assert_array_equal(robust_action(first, second, [1, 0, 1, 0]), [0, 1, 1, 1])

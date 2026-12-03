import numpy as np

from visual_transport import witness_scores


def test_identical_current_views_need_matching_actions_and_successor_evidence():
    initial = np.array([[1., 1., 1.]])
    outcome = np.array([[[0., 0.], [1., 1.], [1., 1.]]])
    actions = np.array([[[True, True], [True, True], [False, True]]])
    value = witness_scores(initial, outcome, actions, 2)
    assert value.argmax(axis=1).tolist() == [1]
    assert np.isneginf(value[0, 2])

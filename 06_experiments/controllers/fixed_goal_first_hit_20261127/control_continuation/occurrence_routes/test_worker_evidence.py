import numpy as np

from worker_evidence import choose_action, predictive_evidence


def test_a_shared_observation_changes_worker_choice_after_an_action():
    candidates = np.array([[.9, .1], [.2, .8], [.5, .4]])
    predictions = np.array([[1., 0.], [0., 1.], [0., 0.]])
    emission = np.array([0., 1.])
    evidence = predictive_evidence(predictions, emission, .5, .05)
    assert choose_action(candidates, np.ones(3), 0)[0] == 0
    assert choose_action(candidates, evidence, 0) == (1, 1)


def test_missing_transition_uses_the_same_background_as_other_workers():
    evidence = predictive_evidence(np.zeros((3, 2)), np.array([.5, 1.]), .25, .05)
    np.testing.assert_array_equal(evidence, [.25, .25, .25])
    assert choose_action(np.zeros((3, 5)), evidence, 2)[0] == 2

import numpy as np

from worker_logged_progress import corrected_value


def test_uniform_average_recovers_actual_outcome_with_wrong_model():
    actual = np.array([.2, .5, .8])
    values = np.tile([.7, .1, .6], (3, 1))
    estimate = corrected_value(values, np.full(3, 1), np.arange(3), actual, 3)
    np.testing.assert_allclose(estimate.mean(), actual[1])

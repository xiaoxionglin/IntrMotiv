import numpy as np

from bridge_actions import apply_motion, local_motion, probabilities


def test_local_motion_rotates_relative_to_the_query_heading():
    origin = np.array([[0, 0, 0]])
    successor = np.array([[10, 0, -15]])
    motion = local_motion(origin, successor)
    assert np.allclose(apply_motion(np.array([1, 2, 90]), motion), [[1, 12, 75]])


def test_tied_actions_receive_equal_policy_probability():
    assert probabilities(np.array([1., 0., 1.])).tolist() == [.5, 0., .5]

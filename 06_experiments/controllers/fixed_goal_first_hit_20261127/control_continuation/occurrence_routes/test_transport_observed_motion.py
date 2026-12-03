import numpy as np

from transport_observed_motion import transport_motion


def test_transport_rotates_the_displacement_and_translates_its_endpoint():
    end, yaw = transport_motion(np.array([10., 20.]), 90.,
                               np.array([[0., 0.]]), np.array([0.]),
                               np.array([[5., 0.]]), np.array([20.]))
    np.testing.assert_allclose(end, [[10., 25.]])
    np.testing.assert_allclose(yaw, [110.])


def test_stationary_turn_remains_stationary_and_wraps_heading():
    end, yaw = transport_motion(np.array([10., 20.]), 355.,
                               np.array([[70., 80.]]), np.array([350.]),
                               np.array([[70., 80.]]), np.array([0.]))
    np.testing.assert_array_equal(end, [[10., 20.]])
    np.testing.assert_array_equal(yaw, [5.])

import numpy as np

from motion_observation import estimates, fit_motion


def test_motion_change_separates_a_stall_from_a_successful_primitive():
    current = np.zeros((128, 1))
    successor = np.tile([[0.], [1.]], (64, 1))
    motion = np.column_stack((successor, current, current))
    actions = np.zeros(len(current), dtype=int)
    model = fit_motion(current, successor, motion, actions)
    prediction = estimates(model, current, successor, actions)
    assert np.allclose(prediction["action"][:, 0], .5)
    assert np.allclose(prediction["current_view"][:, 0], .5)
    assert np.max(np.abs(prediction["view_change"] - motion)) < .05

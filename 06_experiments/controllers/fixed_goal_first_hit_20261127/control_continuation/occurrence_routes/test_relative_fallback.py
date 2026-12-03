import numpy as np

from relative_fallback import RelativeFallback, visual_fallback


def test_identical_landmark_label_can_require_opposite_actions():
    motor = RelativeFallback([[1, 0], [-1, 0], [0, 0], [0, 0]], [0, 0, 90, -90])
    x = np.zeros(2)
    assert motor.action(x, 0, np.array([2, 0]), 3, radius=1) == 0
    assert motor.action(x, 0, np.array([-2, 0]), 3, radius=1) == 1


def test_turn_then_translate_and_respect_the_deadline():
    motor = RelativeFallback([[1, 0], [0, 0], [0, 0]], [0, 90, -90])
    target = np.array([-2, 0])
    x = np.zeros(2)
    assert motor.action(x, 0, target, 2, radius=1) == -1
    assert motor.action(x, 0, target, 3, radius=1) == 1
    assert motor.action(x, 90, target, 2, radius=1) == 1
    assert motor.action(x, 180, target, 1, radius=1) == 0


def test_fit_pools_matching_body_frame_translation():
    tape = dict(actions=np.array([0, 1, 0]),
                position=np.array([[0, 0], [1, 0], [1, 0], [1, 1]]),
                rotation=np.array([[0, 0], [0, 0], [0, 90], [0, 90]]))
    motor = RelativeFallback.from_tapes([tape], 2)
    assert np.allclose(motor.displacement, [[1, 0], [0, 0]])
    assert np.allclose(motor.yaw_change, [0, 90])


def test_visual_fallback_checks_local_graph_and_distance():
    motor = RelativeFallback([[50, 0], [0, 0], [0, 0]], [0, 90, -90])
    goal = np.array([240, 0])
    q = np.zeros(3)
    assert visual_fallback(motor, (0, 0, 0), q, goal, 2) == 0
    assert visual_fallback(motor, (0, 0, 12), q, goal, 3) == 1
    assert visual_fallback(motor, (0, 0, 0), np.ones(3), goal, 2) == -1
    assert visual_fallback(motor, (-1, 0, 0), q, goal, 2) == -1

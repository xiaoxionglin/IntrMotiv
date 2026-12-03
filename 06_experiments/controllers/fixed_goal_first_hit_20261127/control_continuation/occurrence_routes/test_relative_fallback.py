import numpy as np

from relative_fallback import RelativeFallback, add_local_arrivals, visual_fallback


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


def test_nonmodal_pose_supplies_local_route_with_bounded_deadline_value():
    motor = RelativeFallback([[50, 0], [0, 0], [0, 0]], [0, 90, -90])
    near = motor.arrival_steps(np.zeros(2), 0, np.array([240, 0]), np.array([-800, 0]))
    assert near[0] == 1
    belief = np.array([.6, .4])
    rows = np.array([[0, .05, 0], [0, 0, 0]])
    steps = np.stack([near, near])
    baseline = belief @ rows
    scores = add_local_arrivals(baseline, belief, rows, steps, 18)
    assert np.isclose(scores[0], .4 * 18 / 129)
    assert baseline.argmax() == 1 and scores.argmax() == 0
    assert np.array_equal(add_local_arrivals(baseline, belief, rows, steps, 0), baseline)


def test_local_arrival_values_exclude_entry_into_rival():
    motor = RelativeFallback([[50, 0], [0, 0], [0, 0]], [0, 90, -90])
    x = np.zeros(2)
    target = np.array([80, 0])
    assert motor.arrival_steps(x, 0, target, np.array([-100, 0]), radius=35)[0] == 1
    assert np.isinf(motor.arrival_steps(x, 0, target, np.array([48, 0]), radius=35)[0])


def test_repeated_translation_can_reach_beyond_one_step_respecting_rival_and_deadline():
    motor = RelativeFallback([[20, 0], [0, 0], [0, 0]], [0, 90, -90])
    x, goal, rival = np.zeros(2), np.array([79, 0]), np.array([-100, 0])
    assert np.isinf(motor.arrival_steps(x, 0, goal, rival, radius=20)[0])
    assert motor.arrival_steps(x, 0, goal, rival, radius=20, repeat=True)[0] == 3
    assert np.isinf(motor.arrival_steps(x, 0, goal, rival, horizon=2, radius=20, repeat=True)[0])
    assert np.isinf(motor.arrival_steps(x, 0, goal, np.array([43, 0]), radius=20, repeat=True)[0])
    assert motor.arrival_steps(x, 90, goal, rival, radius=20, repeat=True)[2] == 4


def test_model_completes_an_unobserved_action_in_a_partially_observed_row():
    q = np.array([[.15, 0., 0.]])
    belief = np.array([1.])
    steps = np.array([[1., 2., 1.]])
    expected = q[0]
    scores = add_local_arrivals(expected, belief, q, steps, 129 - 1, np.array([[2, 0, 3]]))
    assert scores.argmax() == 1
    assert scores[0] == expected[0] and scores[2] == 0.
    assert np.array_equal(add_local_arrivals(expected, belief, q, steps, 128), expected)

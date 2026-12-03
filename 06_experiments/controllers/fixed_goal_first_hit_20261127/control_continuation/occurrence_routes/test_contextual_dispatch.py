import numpy as np

from contextual_dispatch import calibrate, pose_distance, select


def test_context_overrides_default_only_with_independent_local_witnesses():
    reset = np.array([[x, 0, 0] for x in (0, 1, 2, 500, 501, 502)])
    hits = np.array([[0, 1, 0], [0, 1, 0], [1, 0, 0],
                     [0, 0, 1], [0, 0, 1], [1, 0, 0]], dtype=bool)
    assert select(hits, reset, reset[0], 0, 3) == 0
    hits[2] = [0, 1, 0]
    hits[5] = [0, 0, 1]
    assert select(hits, reset, reset[0], 0, 3) == 1
    assert select(hits, reset, reset[3], 0, 3) == 2
    assert select(hits, reset, reset[0], 0, 1) == 0


def test_calibration_prefers_wider_neighborhood_when_outcomes_identical():
    states = np.array([[0, 0, 0], [0, 0, 179], [0, 0, -179]])
    assert pose_distance(states, states[1]).argmin() == 1
    assert pose_distance(states, states[1])[2] < pose_distance(states, states[1])[0]
    data = np.ones((3, 1, 2), dtype=bool)
    chosen, counts = calibrate(data, states, np.ones((3, 1), dtype=bool), [0], (2, None))
    assert chosen is None and counts == {2: 3, None: 3}

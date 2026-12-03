import numpy as np

from heading_backoff import HeadingBackoff


def tape(x, theta, action):
    return dict(position=np.column_stack((x, np.zeros(len(x)))),
                rotation=np.column_stack((np.zeros(len(x)), theta)), actions=action)


def test_backoff_crosses_heading_wrap_and_preserves_a_witnessed_row():
    model = HeadingBackoff([tape([400, 500], [345, 30], [0]),
                            tape([400, 400], [0, 0], [1])])
    origin = (4, 0, 0)
    assert model.status(origin, 0) == "missing_action"
    assert model.outcomes(origin, 0) == {(5, 0, 2): 1}
    assert model.outcomes(origin, 0, shift_heading=True) == {(5, 0, 3): 1}
    assert model.outcomes(origin, 1, shift_heading=True) == {origin: 1}


def test_backoff_respects_observed_contact_and_never_uses_another_cell():
    model = HeadingBackoff([tape([400, 400], [15, 15], [2]),
                            tape([500, 600], [0, 0], [2])])
    assert model.status((4, 0, 0), 2) == "absent_heading"
    assert model.outcomes((4, 0, 0), 2, shift_heading=True) == {(4, 0, 0): 1}
    assert model.status((6, 0, 0), 2) == "missing_action"
    assert not model.outcomes((6, 0, 0), 2)
    assert not model.outcomes((4, 0, 3), 2)

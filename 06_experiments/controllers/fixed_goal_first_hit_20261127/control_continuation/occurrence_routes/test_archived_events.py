import numpy as np

from archived_events import EVENTS, motor_history, ordered_events


def test_events_do_not_include_the_query_or_future_observations():
    winners = np.array([4, 4, 2, 2, 16, 3, 0, 0, 5])
    result = ordered_events(winners, np.array([6]), window=6)
    assert result[0, :EVENTS * 17].reshape(EVENTS, 17).argmax(axis=1).tolist() == [3, 2, 16, 16, 16, 16]
    assert np.allclose(result[0, EVENTS * 17:][:2], [1 / 6, 4 / 6])


def test_motor_windows_cover_exactly_the_past_actions():
    actions = np.full(65, 3)
    actions[-1] = 4
    x = motor_history(actions, np.array([64]))
    assert x.reshape(8, 5).argmax(axis=1).tolist() == [3] * 8

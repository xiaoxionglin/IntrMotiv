import numpy as np

from archived_history import observation_windows


def test_history_uses_only_actions_already_taken_at_the_query():
    scores = np.arange(22)[:, None]
    actions = np.arange(21) % 5
    windows = observation_windows(scores, actions, np.array([16]))
    assert windows["current"].item() == 16
    assert windows["history"].tolist() == [[15, 14, 12, 8, 0]]
    assert windows["motor"].reshape(5, 5).argmax(axis=1).tolist() == [0, 4, 2, 3, 0]

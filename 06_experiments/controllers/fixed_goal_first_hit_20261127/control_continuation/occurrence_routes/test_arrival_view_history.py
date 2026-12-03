import numpy as np

from arrival_view_history import ArrivalReadout, history_features, votes


def test_causal_arrival_readout_distinguishes_identical_current_votes():
    stable = np.array([[.9, .1], [.5, .5]])
    transient = np.array([[.1, .9], [.5, .5]])
    assert np.array_equal(history_features(stable, 1)[-1], history_features(transient, 1)[-1])
    train = np.stack([history_features(stable, 2)[-1], history_features(transient, 2)[-1]])
    truth = np.array([[True, False], [False, True]])
    model = ArrivalReadout(train, truth)
    found = model.predict(train)
    assert found[0, 0] > .9 and found[1, 0] < .1
    assert np.all(history_features(stable, 2)[0, :, 2:] == 0)


def test_view_votes_keep_measured_events_at_exact_frames():
    truth = np.array([[0, 1], [1, 0], [1, 1]], bool)
    response = votes(np.array([[0, 1], [2, 0]]), truth)
    assert np.allclose(response, [[1/3, 2/3], [2/3, 1]])

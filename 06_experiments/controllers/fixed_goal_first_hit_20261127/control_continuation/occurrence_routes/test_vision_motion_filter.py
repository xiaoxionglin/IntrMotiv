import numpy as np

from pose_belief import observe_prediction
from vision_motion_filter import predict_motion_weighted


def test_motion_evidence_updates_successor_odds_within_each_source():
    belief = np.array([.6, .3, .1, 0.])
    origins = np.array([0, 0, 1, 1])
    successors = np.array([0, 2, 1, 3])
    motions = np.array([[0.], [1.], [0.], [1.]])
    stay, travel = [predict_motion_weighted(belief, origins, successors, motions,
                                            np.array([m]), np.array([.01])) for m in (0., 1.)]
    assert np.allclose(stay, [.6, .3, 0, 0])
    assert np.allclose(travel, [0, 0, .6, .3])
    posterior = observe_prediction(np.ones(4), travel, .05)
    assert np.isclose(posterior.sum(), 1.) and (posterior > 0).all()

import numpy as np

from cosine_pose_likelihood import CosinePoseLikelihood, fit_scale
from pose_belief import PoseBelief
from pose_support import pose_key


def test_full_support_preserves_a_plausible_pose_outside_shortlist():
    tape = dict(position=np.array([[0, 0], [100, 0], [200, 0]]), actions=[0, 0],
                rotation=np.zeros((3, 2)), projection_input=np.array([[1., 0.], [1., 1.], [0., 1.]]))
    model = PoseBelief([tape], pose_key, neighbors=1)
    likelihood = CosinePoseLikelihood(model)
    scores, nearest = likelihood.compare([1., 0.])
    full = likelihood.emission(scores[0], 4)
    masked = likelihood.emission(scores[0], 4, nearest[0])
    assert full[0] == masked[0] == 1
    assert 0 < full[1] < 1 and masked[1] == 0
    assert full[2] == masked[2] == 0


def test_scale_matches_empirical_frequency_on_identical_queries():
    scores = np.tile([1., 0.], (4, 1))
    scale = fit_scale(scores, np.array([0, 0, 0, 1]))
    np.testing.assert_allclose(scale, np.log(3), rtol=1e-4)

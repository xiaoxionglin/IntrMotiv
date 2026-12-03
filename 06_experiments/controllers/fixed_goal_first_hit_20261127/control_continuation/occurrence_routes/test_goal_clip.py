import numpy as np
from scipy.sparse import csr_matrix

from goal_clip import clip_beliefs
from pose_belief import PoseBelief


def test_goal_clip_disambiguates_identical_junctions_from_the_next_view():
    model = object.__new__(PoseBelief)
    model.recovery = .05
    transitions = csr_matrix(([1., 1.], ([2, 3], [0, 1])), shape=(4, 4))
    model.transitions = [transitions]
    model.reverse_transitions = [transitions.T]
    emissions = np.array([[1., 1., 0., 0.], [1., 1., 0., 0.], [0., 0., 0., 1.]])
    forward, backward, combined = clip_beliefs(model, emissions, [0, 0], center=1)
    assert np.allclose(forward, [.5, .5, 0, 0])
    assert backward[1] > .9
    assert np.allclose(combined, backward)

from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from pose_belief import PoseBelief


def test_action_prior_resolves_a_visual_tie_and_unknown_mass_recovers():
    state = SimpleNamespace(recovery=.05, transitions=[csr_matrix([[0., 0.], [1., 0.]])])
    emission = np.array([1., 1.])
    estimate = PoseBelief.update(state, emission, np.array([1., 0.]), 0)
    assert estimate.argmax() == 1
    assert np.allclose(PoseBelief.update(state, emission, np.array([0., 1.]), 0), [.5, .5])

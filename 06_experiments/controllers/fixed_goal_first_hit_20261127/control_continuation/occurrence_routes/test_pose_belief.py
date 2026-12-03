from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from pose_belief import PoseBelief
from pose_support import pose_key


def test_action_prior_resolves_a_visual_tie_and_unknown_mass_recovers():
    state = SimpleNamespace(recovery=.05, transitions=[csr_matrix([[0., 0.], [1., 0.]])])
    emission = np.array([1., 1.])
    estimate = PoseBelief.update(state, emission, np.array([1., 0.]), 0)
    assert estimate.argmax() == 1
    assert np.allclose(PoseBelief.update(state, emission, np.array([0., 1.]), 0), [.5, .5])


def test_compatible_recovery_respects_evidence_when_predicted_overlap_is_small():
    size = 128
    transition = csr_matrix(([.02, .98], ([1, 2], [0, 0])), shape=(size, size))
    state = SimpleNamespace(recovery=.05, transitions=[transition])
    emission = np.zeros(size)
    emission[:2] = [1., .2]
    prior = np.eye(1, size)[0]
    assert PoseBelief.update(state, emission, prior, 0).argmax() == 1
    recovered = PoseBelief.update_compatible(state, emission, prior, 0)
    assert recovered.argmax() == 0
    assert np.isclose(recovered.sum(), 1)
    assert np.allclose(PoseBelief.update_compatible(state, emission, np.roll(prior, 1), 0),
                       emission / emission.sum())


def test_pose_shortlist_keeps_an_alternative_when_duplicate_frames_rank_first():
    tape = dict(position=np.array([[0, 0], [0, 0], [400, 0], [400, 0]]),
                rotation=np.zeros((4, 3)), actions=[0, 0, 0],
                projection_input=np.array([[1., 0.], [1., .01], [.8, .2], [.8, .2]]))
    duplicate = PoseBelief([tape], pose_key, neighbors=2)
    distinct = PoseBelief([tape], pose_key, neighbors=2, distinct=True)
    assert duplicate.visual_candidates([1., 0.]).tolist() == [[0, 0]]
    assert distinct.visual_candidates([1., 0.]).tolist() == [[0, 1]]
    prior = np.array([1., 0.])
    assert duplicate.update(duplicate.likelihood([0, 0]), prior, 0)[1] == 0
    assert distinct.update(distinct.likelihood([0, 1]), prior, 0)[1] > 0

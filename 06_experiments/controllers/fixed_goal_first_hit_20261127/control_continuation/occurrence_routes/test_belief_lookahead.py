import numpy as np
from scipy.sparse import csr_matrix

from belief_lookahead import observation_backup


def test_observation_backup_can_prefer_a_revealing_turn():
    # States 0 and 1 are possible current poses. Blind advance gives the
    # same observation in successor states 2 and 3. A turn reaches states
    # 4 and 5, which have different observations and the same route values.
    blind = csr_matrix(([1., 1.], ([2, 3], [0, 1])), shape=(6, 6))
    reveal = csr_matrix(([.95, .95], ([4, 5], [0, 1])), shape=(6, 6))
    emission = csr_matrix((np.ones(6), ([0, 0, 0, 0, 1, 2], np.arange(6))), shape=(3, 6))
    belief = np.array([.5, .5, 0., 0., 0., 0.])
    next_q = np.array([[0, 0], [0, 0], [1, 0], [0, 1], [1, 0], [0, 1]])
    assert (blind @ belief) @ next_q.max(axis=1) == 1
    value = observation_backup(belief, [blind, reveal], emission, np.full(6, -1), 0, next_q)
    assert np.allclose(value, [[.5, .95]])


def test_observation_backup_stops_on_target_and_rival():
    transition = csr_matrix(([.3, .7], ([1, 2], [0, 0])), shape=(3, 3))
    value = observation_backup([1, 0, 0], [transition], csr_matrix(np.ones((1, 3))),
                               np.array([-1, 0, 1]), 0, np.ones((3, 1)))
    assert np.allclose(value, [[.3]])

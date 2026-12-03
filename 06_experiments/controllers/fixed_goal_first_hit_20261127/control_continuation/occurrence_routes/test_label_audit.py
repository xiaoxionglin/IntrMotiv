import numpy as np

from label_audit import candidate_masks, future_support


def test_rejection_uses_only_same_identity_assigned_endpoints():
    dist = np.array([[1, 3], [2, 1], [1, 3], [2, 3], [0, 4], [1, 1]])
    identity = np.array([True, True, True, True, False, True])
    masks = dict(candidate_masks(dist, identity, 0, (1.0, 0.5)))
    assert np.flatnonzero(masks[1.0]).tolist() == [0, 2, 3]
    assert np.flatnonzero(masks[0.5]).tolist() == [0, 2]


def test_route_support_never_crosses_tape_boundaries():
    match = np.array([False, False, False, True, False])
    terminal = np.array([False, True, False, False, True])
    assert future_support(match, terminal, 2).tolist() == [False, False, True, True, False]
    assert future_support(match, terminal, 1).tolist() == [False, False, False, True, False]

import numpy as np

from visual_acceptance import tail_probability, view_rows


def test_rejection_compares_absolute_background_rank():
    reference = np.array([.1, .2, .4, .6, .8])
    assert np.allclose(tail_probability(reference, np.array([.05, .2, .75, .9])),
                       [0., .4, .8, 1.])


def test_view_snippet_cannot_cross_the_exploration_boundary():
    assert view_rows(4, 3, 5, 2).tolist() == [3, 4]
    assert view_rows(6, 6, 8, 4).tolist() == [6, 7]

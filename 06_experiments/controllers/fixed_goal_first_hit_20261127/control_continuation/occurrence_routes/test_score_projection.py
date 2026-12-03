import numpy as np

from score_projection import nearest


def test_projection_similarity_can_separate_occurrences_within_one_dg():
    x = np.array([[10., 0.], [0., 1.]])
    q = np.array([[1., 0.], [0., 2.]])
    assert nearest(x, q).tolist() == [1, 1]
    assert nearest(x, q, cosine=True).tolist() == [0, 1]

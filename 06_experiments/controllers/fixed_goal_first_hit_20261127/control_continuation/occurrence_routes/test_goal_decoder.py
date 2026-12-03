import numpy as np

from goal_decoder import goal_labels, ridge


def test_direct_score_separates_disjoint_candidate_regions():
    x = np.tile([[-1.], [1.]], (64, 1))
    position = np.tile([[0, 0], [1000, 0]], (64, 1))
    centers = np.array([[0, 0], [1000, 0], [500, 0]])
    weight, bias = ridge(x, goal_labels(position, centers))
    score = np.array([[-.9], [.9]]) @ weight + bias
    assert score.argmax(axis=1).tolist() == [0, 1]
    assert np.allclose(score[:, 2], 0.)

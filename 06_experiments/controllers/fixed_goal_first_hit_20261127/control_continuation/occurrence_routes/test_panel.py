import numpy as np

from panel import select_pair


def test_distinct_occurrences_require_independent_exploration_starts():
    pose = np.array([[0, 0], [0, 0], [490, 0], [490, 0], [910, 0], [910, 0]])
    blocks = np.array([32, 33, 32, 33, 34, 34])
    assert select_pair(pose, blocks) == ((0, 2), (2, 2))
    assert select_pair(pose, np.full(len(pose), 32)) is None

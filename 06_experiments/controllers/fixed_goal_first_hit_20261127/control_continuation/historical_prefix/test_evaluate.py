import numpy as np
import pytest

from evaluate import advance, common_observations, match_one


def test_distinct_paths_cannot_supply_a_missing_action_or_unobserved_terminal():
    goal = 2
    candidate = np.array([1, 1, 1])
    # The first trace departs at step 2. The other path reaches the goal after a different first move.
    assert match_one([1, 0], [0, 1, 2], candidate, goal, 2) == (1, 1, "unknown", None)
    assert match_one([0, 1], [0, 1, 2], candidate, goal, 2) == (0, 0, "unknown", None)
    assert match_one([1, 1], [0, 1], candidate, goal, 2) == (2, 1, "unknown", None)
    assert match_one([1, 1], [0, 1, 0], candidate, goal, 2) == (2, 2, "timeout", None)
    assert match_one([1, 1], [0, 2, 0], candidate, goal, 2) == (1, 1, "hit", 1)


def test_register_before_first_observation_preserves_context_and_dg_amplitude():
    base = np.zeros((16, 71), dtype=np.float32)
    base[5, 9] = 2
    base[11, 1] = 3
    vector = np.zeros(16, dtype=np.float32)
    vector[11] = 1
    shifted = advance(base, vector)
    assert shifted[5, 10] == 2 and shifted[11, 2] == 4
    assert np.array_equal(shifted[:, 0], vector)
    assert shifted[11, 7] == 1 and shifted[11, 8] == 0


def test_same_action_history_must_produce_same_dg():
    dgs = np.eye(3, dtype=np.float32)
    row = dict(source=4, repeat=1, actions=[2, 4], dg=dgs)
    assert common_observations([row, row]) == 3
    changed = dict(row, dg=dgs[[0, 1, 0]])
    with pytest.raises(ValueError, match="different native DG"):
        common_observations([row, changed])

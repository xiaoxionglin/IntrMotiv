import numpy as np
import pytest

from relative_prospective_diagnosis import classify


def test_a_change_at_the_arrival_index_occurred_after_entry():
    assert classify([0, 0, 0], [0, 0, 1], 2, 2) == "after_target"
    assert classify([0, 0, 0], [0, 1, 0], np.inf, 2) == "gained"
    assert classify([0, 0, 0], [0, 1, 0], 2, np.inf) == "lost"


def test_identical_actions_must_produce_the_same_matched_result():
    assert classify([0, 1], [0, 1], np.inf, np.inf) == "identical"
    with pytest.raises(AssertionError):
        classify([0, 1], [0, 1], np.inf, 2)

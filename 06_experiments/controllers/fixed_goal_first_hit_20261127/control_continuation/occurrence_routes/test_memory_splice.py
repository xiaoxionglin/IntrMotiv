import pytest

from score_memory_splice import splice_action


def test_splice_changes_only_the_registered_decision_and_checks_prefix():
    archived = [1, 0, 0]
    assert splice_action(1, 0, 1, archived, 3) == 1
    assert splice_action(0, 1, 1, archived, 3) == 3
    assert splice_action(4, 2, 1, archived, 3) == 4
    with pytest.raises(ValueError):
        splice_action(2, 0, 1, archived, 3)

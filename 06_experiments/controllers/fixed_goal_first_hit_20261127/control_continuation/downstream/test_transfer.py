"""Small bandit positive control and blind null without a DMLab dependency."""
from experiment import Manager


def test_manager_learns_only_from_physical_feedback():
    for informative in (True, False):
        manager = Manager(33)
        choices = []
        for _ in range(512):
            goal = manager.choose(True)
            choices.append(goal)
            manager.update(goal, informative and goal == 7)
        assert sorted(choices[:16]) == list(range(16))
        assert manager.attempts.sum() == len(choices)
        if informative:
            assert manager.choose(False) == 7
            assert manager.hits[7] == manager.attempts[7]
        else:
            assert manager.hits.sum() == 0

import numpy as np

from branch_policy import BranchSampler


def test_least_observed_actions_cover_all_branches_at_a_revisited_state():
    a, b = BranchSampler(actions=3), BranchSampler(actions=3)
    priorities = np.array([0, 1, 2])
    for _ in range(3):
        a.observe("hub", a.choose("hub", priorities, targeted=True))
        b.observe("hub", b.choose("hub", priorities, targeted=False))
    assert a.counts["hub"].tolist() == [1, 1, 1]
    assert b.counts["hub"].tolist() == [3, 0, 0]

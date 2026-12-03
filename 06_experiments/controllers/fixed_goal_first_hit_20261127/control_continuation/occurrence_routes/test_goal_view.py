import numpy as np

from goal_view import GoalView
from pose_belief import PoseBelief


def test_heading_and_position_hypotheses_vote_for_the_same_local_target():
    localizer = object.__new__(PoseBelief)
    localizer.index = dict.fromkeys(range(6))
    localizer.keys = np.array([[10, 0, 0], [1, 0, 1], [1, 0, 2], [2, 0, 3], [3, 0, 4], [2, 0, 5]])
    goal = GoalView(localizer)
    retrieved = np.arange(6)
    assert tuple(goal.centers[goal.center_index[retrieved[0]]]) == (1000, 0)
    assert tuple(goal.centers[goal.center(retrieved)]) == (100, 0)


def test_goal_center_may_cover_multiple_candidates_from_between_them():
    localizer = object.__new__(PoseBelief)
    localizer.index = dict.fromkeys(range(3))
    localizer.keys = np.array([[0, 0, 0], [4, 0, 0], [2, 0, 0]])
    goal = GoalView(localizer)
    assert tuple(goal.centers[goal.center(np.array([0, 1]))]) == (200, 0)

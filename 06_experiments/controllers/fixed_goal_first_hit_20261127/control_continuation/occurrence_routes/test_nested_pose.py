import numpy as np

from nested_pose import NestedPose, fine_key


def test_parent_backoff_preserves_different_witnessed_fine_rows():
    def tape(source, successor, action):
        return dict(position=np.array([[source, 0], [successor, 0]]),
                    rotation=np.zeros((2, 3)), actions=[action])

    data = [tape(375, 700, 0), tape(425, 900, 0), tape(375, 700, 1)]
    fine, backed = NestedPose(data, backoff=False), NestedPose(data)
    left, right, goal = [fine.index[fine_key([[x, 0]], [0])[0]] for x in (375, 425, 700)]
    assert fine.parent_of[left] == fine.parent_of[right]
    score = np.zeros(fine.size)
    score[goal] = 1
    expected = backed.action_values(score)
    assert expected[left, 0] == 1
    assert expected[right, 0] == 0
    assert fine.action_values(score)[right, 1] == 0
    assert expected[right, 1] == 1

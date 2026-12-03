import numpy as np

from cross_pose_filter import CrossPoseFilter
from pose_belief import PoseBelief
from pose_support import pose_key


def model(position):
    actions = [0] * (len(position) - 1)
    return PoseBelief([dict(position=np.column_stack((position, np.zeros(len(position)))),
                            rotation=np.zeros((len(position), 2)), actions=actions,
                            projection_input=np.ones((len(position), 2)))], pose_key)


def test_diagonal_reproduces_native_update():
    base = model([0, 100, 200])
    emission = np.array([3., 1., 2.])
    prior = np.array([.4, .5, .1])
    cross = CrossPoseFilter(base, base)
    np.testing.assert_array_equal(cross.update(emission, prior, 0), base.update(emission, prior, 0))


def test_prediction_without_a_visual_state_is_recovered():
    visual = model([0, 0])
    dynamics = model([0, 200])
    cross = CrossPoseFilter(visual, dynamics)
    np.testing.assert_array_equal(cross.update(np.ones(1), np.ones(1), 0), [1.])

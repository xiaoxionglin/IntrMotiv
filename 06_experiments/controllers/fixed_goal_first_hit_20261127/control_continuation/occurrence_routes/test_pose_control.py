import numpy as np

from pose_control import PoseModel


def test_composed_policy_prefers_reliable_actions_and_avoids_rival():
    x, j, target, rival = [300, 180, 0, 600]

    def tape(position, action):
        return dict(position=np.column_stack((position, np.zeros((len(position), 2)))),
                    rotation=np.zeros((len(position), 3)), actions=action)

    model = PoseModel([tape([x, j], [1]), tape([j, target], [0]),
                       tape([x, target], [0]), tape([x, rival], [0])], width=50)
    # Use a waypoint outside the conservative target interior.
    policy, values = model.solve([[0, 0], [600, 0]], choice=0, horizon=2)
    assert model.lookup([x, 0], 0, 1, policy) == 0
    assert model.lookup([x, 0], 0, 2, policy) == 1
    assert model.lookup([10000, 0], 0, 2, policy) == -1
    assert values[2].max() == 1

import numpy as np

from shared_motion import SharedMotion


def test_motion_transport_requires_a_witnessed_directed_spatial_hop():
    def tape(origin, successor, action):
        pose = np.asarray([origin, successor])
        xy, yaw = pose[:, :2], pose[:, 2]
        return dict(position=xy, rotation=np.column_stack((yaw * 0, yaw, yaw * 0)), actions=[action])

    source, goal = (300, 0, 90), (300, 100, 90)
    sample = tape((300, 0, 0), (400, 0, 0), 0)
    source_self = tape(source, source, 1)
    target_self = tape(goal, goal, 1)
    reverse = tape(goal, source, 2)
    witness = tape(source, goal, 2)
    base = [sample, source_self, target_self, reverse]
    for data, expected in ((base, 0), (base + [witness], 1)):
        model = SharedMotion(data)
        source_id = model.index[(3, 0, 6)]
        target_id = model.index[(3, 1, 6)]
        value = np.zeros(model.size)
        value[target_id] = 1.
        assert model.action_values(value)[source_id, 0] == expected

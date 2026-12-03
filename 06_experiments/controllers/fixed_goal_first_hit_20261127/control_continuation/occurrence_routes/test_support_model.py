import numpy as np

from support_model import SupportModel, support_strength


def test_support_strength_matches_constant_count_calibration():
    assert np.isclose(support_strength([2, 2, 2, 2], [True, True, True, False]), 2 / 3)
    assert support_strength([2, 2], [True, True]) == 0
    assert np.isinf(support_strength([2, 2], [False, False]))


def test_supported_first_arrival_avoids_the_singleton_shortcut():
    def tape(positions, actions):
        coordinates = np.column_stack((positions, np.zeros(len(positions))))
        return dict(position=coordinates, rotation=np.zeros((len(positions), 3)), actions=actions)

    packets = [tape([400, 0], [0])] + [tape([400, 200, 0], [1, 1]) for _ in range(10)]
    model = SupportModel(packets, strength=1)
    policy, value = model.solve([[0, 0], [1200, 0]], choice=0, horizon=2)
    origin = model.index[(4, 0, 0)]
    assert policy[2, origin] == 1
    assert np.isclose(value[2, origin], (10 / 11) ** 2)

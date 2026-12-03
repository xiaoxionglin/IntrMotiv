import numpy as np

from route_order import first_region, target_first_table


def test_a_target_suffix_can_enter_the_rival_region_first():
    origin = np.array([-1, 1, -1, -1, -1])
    successor = np.array([1, -1, 0, -1, 0])
    terminal = np.array([False, False, True, True, True])
    labels, times = first_region(origin, successor, terminal, horizon=8)
    assert labels.tolist() == [1, 1, 0, -1, 0]
    assert times.tolist() == [1, 0, 1, 9, 1]
    arrival = np.array([[3, 5], [2, 4], [1, 3], [0, 0], [1, 0]])
    filtered = target_first_table(arrival, 0, 0, labels, times)
    assert filtered[:, 0].tolist() == [0, 0, 1, 0, 1]
    assert np.array_equal(filtered[:, 1], arrival[:, 1])

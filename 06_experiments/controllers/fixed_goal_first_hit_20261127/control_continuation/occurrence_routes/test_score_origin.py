import numpy as np

from score_origin import compatible


def test_route_origin_checks_location_and_wraps_heading():
    q = np.array([[0, 0]])
    r = np.array([[0, 0], [1, 1], [110, 0]])
    assert compatible(q, np.array([179]), r, np.array([-179, 155, 179])).tolist() == [[True, False, False]]

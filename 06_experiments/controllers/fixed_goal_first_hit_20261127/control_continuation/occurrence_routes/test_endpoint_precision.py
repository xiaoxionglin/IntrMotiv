import numpy as np

from score_endpoint_precision import longest_visit, outcome


def test_disjoint_visits_do_not_count_as_continuous_occupancy():
    assert longest_visit(np.array([260., 140., 100., 201., 180., 120.])) == 2
    assert longest_visit(np.array([250., 300.])) == 0
    assert outcome(np.array([[300., 0.], [80., 0.], [310., 0.]]), np.zeros(2)) == {
        "within200": 1, "within100": 1, "within50": 0, "dwell2": 0, "dwell5": 0,
    }

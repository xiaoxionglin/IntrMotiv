import numpy as np

from relative_fallback import RelativeFallback
from relative_gate_audit import audit_row, posterior_support, summarize


def test_false_negative_gate_is_distinct_from_motor_error_on_the_same_history():
    motor = RelativeFallback([[50, 0], [0, 0], [0, 0]], [0, 90, -90])
    x = np.zeros(2)
    target = np.array([240, 0])
    rows = [
        audit_row(motor, x, 0, (0, 0, 0), (0, 0, 0), False, True, target, 4),
        audit_row(motor, x, 0, (0, 0, 0), (0, 0, 12), False, False, target, 4),
    ]
    got = summarize(rows)
    assert (got["oracle_actions"], got["map_gate_closed"], got["map_motor_same"]) == (2, 1, 1)
    assert got["rounded_same"] == 2 and got["map_full_same"] == 0


def test_posterior_audit_distinguishes_excluded_pose_from_low_mass_and_no_entry():
    keys = np.array([[0, 0, 0], [1, 0, 0], [4, 0, 0]])
    values = np.zeros((3, 2))
    steps = np.array([[8, np.inf], [2, np.inf], [1, np.inf]])
    beliefs = {"rank": np.array([0, 0, 1]), "wide": np.array([.01, .02, .97])}
    out = posterior_support(keys, np.zeros(2), 0, np.array([250, 0]), values, beliefs, steps, 3)
    assert out["map_nearby"] == out["map_entry"] == 1
    assert out["rank_nearby_positive"] == 0
    assert np.isclose(out["wide_nearby_mass"], .03)
    assert np.isclose(out["wide_entry_mass"], .02)

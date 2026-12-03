import numpy as np

from relative_fallback import RelativeFallback
from relative_gate_audit import audit_row, summarize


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

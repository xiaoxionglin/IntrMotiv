import numpy as np

from compare_memory_reset_value import calibrate, preferred
from score_endpoint_memory_panel import MODES


def test_reliability_calibration_can_reorder_constant_model_values():
    values = np.tile([.9, .8, .7], (10, 1))
    labels = np.asarray([[i < 2, i < 7, i < 4] for i in range(10)])
    assert preferred(values[0]) == MODES[0]
    assert preferred(calibrate(values, labels, values[:1])[0]) == MODES[1]

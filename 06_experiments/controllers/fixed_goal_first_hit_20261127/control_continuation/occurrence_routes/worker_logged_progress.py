"""Evaluate a deterministic decision on one randomized logged transition."""

import numpy as np


def corrected_value(action_values, selected, logged, observed, action_count):
    """Use the common model as a control variate for uniform-action logging."""
    rows = np.arange(len(logged))
    prediction = action_values[rows, selected]
    error = observed - action_values[rows, logged]
    return prediction + action_count * (selected == logged) * error

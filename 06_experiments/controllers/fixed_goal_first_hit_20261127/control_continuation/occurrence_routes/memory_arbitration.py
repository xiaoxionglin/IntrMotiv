"""Choose an action with bounded regret under two memory models."""

import numpy as np


def robust_action(original, augmented, fallback):
    """Minimize the larger action regret and favor the original action in a tie."""
    best_original = original.argmax(axis=-1)
    original_value = original.max(axis=-1, keepdims=True)
    augmented_value = augmented.max(axis=-1, keepdims=True)
    regret = np.maximum(original_value - original, augmented_value - augmented)
    best = regret.argmin(axis=-1)
    old_regret = np.take_along_axis(regret, best_original[..., None], axis=-1)[..., 0]
    best_regret = regret.min(axis=-1)
    choice = np.where(old_regret == best_regret, best_original, best)
    return np.where((original_value[..., 0] > 0) | (augmented_value[..., 0] > 0), choice, fallback)

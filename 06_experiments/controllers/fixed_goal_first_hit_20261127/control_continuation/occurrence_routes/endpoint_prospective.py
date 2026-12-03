"""Frozen endpoint-policy confirmation on additional unselected resets."""
import hashlib
import json

import numpy as np


CONFIRMATION_SEEDS = tuple(range(847004, 847012))
PARITY_SEED = 847000


def start_digest(signature):
    """Fingerprint every initial observation, pose and recurrent-state tensor."""
    digest = hashlib.sha256()
    for name in sorted(signature):
        value = signature[name]
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        digest.update(value.tobytes(order="C"))
    return digest.hexdigest()

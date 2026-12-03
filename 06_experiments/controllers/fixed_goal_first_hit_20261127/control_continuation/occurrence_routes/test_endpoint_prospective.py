import numpy as np

from endpoint_prospective import CONFIRMATION_SEEDS, PARITY_SEED, start_digest


def test_reset_fingerprint_is_order_independent_and_geometry_sensitive():
    observation = np.array([4, 8], dtype=np.float32)
    a = {"obs": observation, "yaw": np.array([30.])}
    b = {"yaw": np.array([30.]), "obs": observation.copy()}
    assert start_digest(a) == start_digest(b)
    b["yaw"][0] += 15
    assert start_digest(a) != start_digest(b)
    assert PARITY_SEED not in CONFIRMATION_SEEDS
    assert len(set(CONFIRMATION_SEEDS)) == 8

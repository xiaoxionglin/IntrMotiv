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


def test_fresh_start_summary_preserves_reset_as_unseen_unit():
    from summarize_endpoint_prospective import contrasts

    counts = dict(eligible=4, own_arrival=3, own_first=2, swapped_arrival=1, swapped_first=0,
                  blind_arrival=32, blind_first=32, blind_draws=128)
    report = dict(packets=128, commands_per_reset=32,
                  by_seed={str(seed): dict(counts, start_sha256=str(seed)) for seed in CONFIRMATION_SEEDS},
                  pooled={key: len(CONFIRMATION_SEEDS)*value for key, value in counts.items()})
    result = contrasts(report)
    assert result["arrival_vs_blind"]["lift"] == .5
    assert result["arrival_vs_blind"]["bootstrap_95"] == [.5, .5]
    assert result["first_vs_blind"]["lift"] == .25

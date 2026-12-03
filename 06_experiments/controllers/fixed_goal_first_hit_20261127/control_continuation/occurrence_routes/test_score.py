"""A shared winner cannot select between physical occurrences."""
import numpy as np

from score import distances, entry_indices


def test_occurrence_readout_disambiguates_identical_dg_labels():
    reference = np.array([[0, 0], [300, 0]])
    query = np.array([[299, 0], [1, 0]])
    sensor = np.zeros((2, 1))
    raw = np.array([[0], [1]])
    d = distances(reference, query, sensor, sensor, raw, raw[::-1])
    assert (d["identity"] <= 100).mean() == 0.5
    assert (d["bypass"] <= 100).mean() == 0.5
    assert (d["bypass_and_logits"] <= 100).all()
    assert (d["position_oracle"] <= 100).all()
    assert entry_indices(np.array([0, 0, 1, 1, 16, 1])).tolist() == [2, 5]

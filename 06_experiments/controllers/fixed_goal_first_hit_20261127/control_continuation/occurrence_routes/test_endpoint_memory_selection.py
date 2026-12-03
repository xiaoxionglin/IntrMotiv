import numpy as np

from score_endpoint_memory_panel import MODES
from score_endpoint_memory_selection import choose_worker


def outcomes(arrival):
    return {mode: {"arrival": hit, "first": hit} for mode, hit in zip(MODES, arrival, strict=True)}


def test_selection_honors_calibration_weights_and_uses_replay_on_tie():
    rows = [outcomes([1, 0, 0]), outcomes([0, 1, 0])]
    assert choose_worker(rows) == MODES[1]
    assert choose_worker(rows, np.array([1., .1])) == MODES[0]

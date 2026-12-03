import numpy as np
from replay_arrival_view import stops


def test_false_early_stop_remains_false_even_if_the_path_reaches_later():
    result = stops(np.array([.05, .6, .99]), np.array([400., 280., 170.]))
    assert result["first_physical"] == 2
    assert result["stops"]["0.5"] == {"step": 1, "correct": False}
    assert result["stops"]["0.9"] == {"step": 2, "correct": True}

import numpy as np

from score_contextual_prospective import evaluate


def test_contextual_route_choice_never_reads_held_out_outcomes():
    states = np.array([[x, 0, 0] for x in (0, 1, 2, 1000)])
    eligible = np.ones((4, 2), dtype=bool)
    hits = np.zeros((4, 2, 2), dtype=bool)
    hits[1:3, 0, 1] = True
    hits[0, 0, 1] = True
    got = evaluate(states, eligible, hits, hits)
    assert got[0]["arms"]["nearest_two"]["overrides"] == 1
    assert got[0]["arms"]["nearest_two"]["gained"] == 1
    hits[0, 0, 1] = False
    got = evaluate(states, eligible, hits, hits)
    assert got[0]["arms"]["nearest_two"]["overrides"] == 1
    assert got[0]["arms"]["nearest_two"]["gained"] == 0

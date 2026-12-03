import numpy as np

from collect_spread import BUDGET, plan


def test_spread_intervention_changes_starts_and_preserves_every_action_word():
    concentrated, spread = plan(0)
    assert len({seed for seed, _ in concentrated}) == 1
    assert len({seed for seed, _ in spread}) == 4
    assert concentrated[0][0] == spread[0][0]
    assert sum(len(actions) for _, actions in spread) == 4 * BUDGET
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(concentrated, spread, strict=True))
    assert {seed for seed, _ in spread}.isdisjoint(seed for seed, _ in plan(1)[1])

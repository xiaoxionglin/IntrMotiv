from design import BLOCKS, MOVES, ROUNDS, actions, toy
import numpy as np


def test_matched_budgets_and_continuations():
    for block in BLOCKS:
        for round_id in range(ROUNDS):
            first = []
            for slot in range(MOVES):
                index = MOVES * round_id + slot
                balanced = actions(block, index, "balanced")
                uniform = actions(block, index, "uniform")
                assert len(balanced) == len(uniform) == 256
                np.testing.assert_array_equal(balanced[1:], uniform[1:])
                first.append(balanced[0])
            assert sorted(first) == list(range(MOVES))


def test_balancing_improves_expected_witness_coverage():
    for p in (0.0, 0.25, 0.5, 1.0):
        result = toy(p)
        assert np.isclose(result["uniform"], 1 - (1-p/MOVES)**(MOVES*ROUNDS))
        assert result["balanced"] >= result["uniform"]

"""Protect the identical early intervention and both return-phase boundaries."""
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"directed_then_recall"), str(ROOT/"route_memory")]
from hybrid import DirectedRecall


@pytest.mark.parametrize("resume,expected",[
    (False, [1,2,2,2,2,2]),
    (True, [1,2,2,1,1,2]),
])
def test_phase_boundaries_and_cursor(resume,expected):
    controller = DirectedRecall(np.zeros((1,1)),np.array([0]),np.array([2]),np.array([1]),
                                np.ones(1,dtype=bool),2,resume_planning=resume)
    for remaining,action in zip((193,192,129,128,65,64),expected):
        assert controller.choose([0],0,0,1,remaining,1)==action
        if resume and remaining in (128,65):
            assert controller.cursor is None
            assert controller.previous == (0,1)


def test_fitted_early_actions_end_at_the_handoff():
    early = np.array([[0, 3]])
    controller = DirectedRecall(np.zeros((1,1)),np.array([0]),np.array([2]),np.array([0]),
                                np.ones(1,dtype=bool),2,early_actions=early)
    assert controller.choose([0],0,0,1,193,1)==3
    # The library has no path to goal 1. Its original fallback action is 1.
    assert controller.choose([0],0,0,1,192,1)==1

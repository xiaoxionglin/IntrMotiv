from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competing_outcomes.probe import labels, toy
from action_duration.score import score_order


@pytest.mark.parametrize("source", [0, 3])
def test_command_swap_equals_mean_signed_return(source):
    # Include two untouched goals, a forced intermediate visit and a silent start.
    times = np.array([[1, 17, 17], [17, 1, 2], [1, 2, 17]])
    current = np.full(3, source)
    factual = np.arange(3)
    policy = np.tile([1, 2, 0], (3,1))
    eligible, _, signed = labels(times,current)
    _, own, rival = score_order(times,current,policy,factual,3,16)
    match = policy == factual[:,None]
    assert np.isclose((signed*eligible*match*3).sum(),((own-rival)*eligible).sum())


def test_order_reward_can_prefer_stalling_on_required_detour():
    assert toy() == dict(tour_hit_choices=[0,0],tour_signed_choices=[0,1],
                         detour_hit_choice=0,detour_signed_choice=1)

"""EARLY option stops and unknown terminal observations have different scores."""
import numpy as np
from hpc_runs.first_hit_control.option_dispatch import Library, order_bounds, calibrate, score


def test_known_abort_and_unseen_terminal_produce_separate_intervals():
    t=np.array([[[0,9,9],[0,2,9],[0,9,9]]])
    o=np.array([[["initial","absent_before_command_stop","absent_before_command_stop"],
                 ["initial","hit","terminal_unknown"],
                 ["initial","terminal_unknown","terminal_unknown"]]])
    lib=Library([(0,0)],t,o,np.full(o.shape,None,object),8)
    low,high,signed=order_bounds(lib)
    assert (low[0,0,1,2],high[0,0,1,2],signed[0,0,1,2])==(0,0,0)
    assert (low[0,1,1,2],high[0,1,1,2],signed[0,1,1,2])==(1,1,1)
    assert (low[0,2,1,2],high[0,2,1,2],signed[0,2,1,2])==(0,1,-1)
    # Explicit caller aborts immediately for request 1 by executing option 0.
    report=score(lib,{0:[0,0,2]},(low,high,signed))
    assert report["confirmed"]==0 and report["arrival_upper"]==.5
    assert report["counts"]["absent_before_command_stop"]==1
    assert report["per_goal"][1]["restricted_mean_time_lower"]==8
    assert report["per_goal"][2]["restricted_mean_time_lower"]==1
    assert calibrate(lib,[0],signed)[1]==1

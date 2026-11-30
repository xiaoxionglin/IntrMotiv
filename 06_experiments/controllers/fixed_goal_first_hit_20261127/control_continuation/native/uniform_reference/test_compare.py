import numpy as np
from compare import bounds, differences, stats


def test_shared_seed_resampling_keeps_matched_differences_together():
    # Each arm's time varies by seed; the within-request time difference is always -1.
    rows = [(seed,0,0,3,"planned",bounds(1,1,t,t),bounds(1,1,t+1,t+1))
            for seed,t in [(51,1),(51,10),(52,100)]]
    draws=np.array([[0,0],[0,1],[1,1]])
    out,_=stats(rows,[51,52],draws)
    assert out["time_delta_lo"]==out["time_delta_hi"]==-1
    assert out["time_delta_seed95_lo"]==out["time_delta_seed95_hi"]==-1


def test_terminal_intervals_propagate_both_directions():
    assert differences(bounds(0,1,8,256),bounds(1,1,15,15)).tolist()==[-1.,0.,-7.,241.]

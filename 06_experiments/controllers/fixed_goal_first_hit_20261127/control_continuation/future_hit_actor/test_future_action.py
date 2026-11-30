import numpy as np

from train import first_hit_weights


def test_earliest_noninitial_hit_and_physical_terminal_are_observed():
    w,s=first_hit_weights([0],np.array([0,1,1]),np.array([1,1,2]),np.array([1,1,1]),
                          np.array([False,False,True]),np.zeros(3,bool),np.ones(3,bool),3,horizon=5,gamma=.5)
    np.testing.assert_array_equal(w,[[0,1,.25]])
    assert s["window_status"]=={"terminal":1}


def test_censoring_excludes_even_observed_early_positive_and_cannot_cross_reset():
    current=np.array([0,0,0,0]); eps=np.array([0,0,1,1])
    w,s=first_hit_weights([0,1,2],current,np.ones(4,int),eps,np.zeros(4,bool),
                          np.array([False,True,False,True]),np.array([True,True,False,True]),3,horizon=3)
    assert not w.any() and s["window_status"]=={"cut":2,"unknown":1}
    w,_=first_hit_weights([0],current,np.ones(4,int),eps,np.zeros(4,bool),np.zeros(4,bool),np.ones(4,bool),3,horizon=3)
    assert not w.any()


def test_final_step_at_administrative_cut_is_known_for_that_horizon():
    w,s=first_hit_weights([0],np.array([0]),np.array([1]),np.array([0]),np.array([False]),
                          np.array([True]),np.array([True]),2,horizon=1)
    np.testing.assert_array_equal(w,[[0,1]])
    assert s["window_status"]=={"horizon":1}

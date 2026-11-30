import numpy as np

from probe import adjusted, fit_slopes, ranking, scaling, standardized, toy


def test_scale_is_training_bound_and_constant_stratum_abstains():
    stat=scaling(np.array([0,0,1,1]),np.array([2.,4.,7.,7.]),2)
    z=standardized(np.array([-100.,100.,2.]),stat[[0,0,1]])
    np.testing.assert_array_equal(z,[-1.,1.,0.])


def test_constant_covariate_and_explicit_ranking_ties():
    row=np.array([[.2,.8],[.2,.8]])
    base=np.repeat(row[None],4,axis=0)
    group=np.zeros(4,int)
    action=np.array([0,1,0,1])
    z=np.zeros(4)
    fitted,_=fit_slopes(base,z,group,action,1-action,1)
    np.testing.assert_array_equal(fitted,0)
    np.testing.assert_array_equal(adjusted(base,z,group,fitted),base)
    assert ranking(row[:,0])==[dict(actions=[0,1],probability=.2)]


def test_geo_fork_strength_only_if_it_distinguishes_approaches():
    cases=toy()
    assert cases["constant"]["slope"]==cases["constant"]["zero_slope"]
    assert cases["informative"]["slope"]["own"]==.85
    assert cases["informative"]["zero_slope"]["own"]==.5
    assert cases["informative"]["slope"]["selectivity"]>.69

import numpy as np
from hpc_runs.first_hit_control.factual_order import order_labels, tiny_branch, signed_identity


def test_population_fit_and_signed_order_identity():
    assert tiny_branch()["action_conditional_average_labels"]["0"] == [1., -.25, -.75]
    # None seen by the third command. Directed pairwise first-before differences
    # are respectively +1, +1, +1, +1, 0, 0 (sum 4 out of 6).
    paths={1:[0,1],2:[0,2],3:[0,0]}
    assert np.isclose(signed_identity(paths,0,[0,1,2,3],1),2/3)


def test_certified_terminal_unknown_end_and_cut_at_boundary():
    curr=np.array([[True,False,False,False]]*5)
    labels,mask,status=order_labels(curr,np.array([1,2,1,2,0]),np.array([0,0,1,2,3]),
             np.array([False,False,True,True,False]),np.array([False,True,False,False,True]),
             np.array([True,True,True,False,True]),2)
    assert mask[:,1].tolist()==[True,False,True,False,False]
    assert not mask[:,0].any()
    assert labels[0].tolist()==[0.,1.,0.,-1.]
    assert labels[2].tolist()==[0.,1.,-.5,-.5]
    assert status==dict(certified_terminal=1,collection_cut=2,complete_horizon=1,unknown_successor=1)

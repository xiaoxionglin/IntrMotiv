from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1]/"route_memory"))
from policy import RouteLibrary
from pack_bank import append_tapes, tape_rows


def base(winners):
    n = len(winners)
    return dict(features=np.zeros((n,1),np.float32),state=np.full(n,288,np.int16),
                action=np.zeros(n,np.int64),next_winner=np.array(winners,np.int8),terminal=np.arange(n)==n-1,
                active=np.array([True,False]),center=np.array([6.]),scale=np.array([2.]),
                start=np.array(0),stop=np.array(2))


def test_rare_goal_route_can_replace_a_redundant_exploration_row():
    old = base([0,0])
    old["terminal"][:] = True
    new = {k:v[:1].copy() for k,v in old.items() if k in ("features","state","action","next_winner","terminal")}
    new.update(action=np.array([1]),next_winner=np.array([4],np.int8))
    for bank, expected in ((old,1),(append_tapes(old,[new],1),2),(append_tapes(old,[new],2),2)):
        lib=RouteLibrary(*(bank[k] for k in ("features","state","action","next_winner","terminal")),16)
        hits=0
        for g in (0,4):
            lib.begin()
            action=lib.choose([0.],288,16,g,1,0)
            hits += [0,4][action]==g
        assert hits == expected


def test_cut_boundaries_and_pre_action_transform():
    old=base([0,1,2])
    post=np.zeros((3,16))
    post[1,2]=1
    post[2,4]=3
    packet=dict(post=post,state=np.array([288,50,84]),sensor=np.array([[8,11],[4,88],[0,9]]),
                actions=np.array([0,4]),winner=np.array([16,2,4]),unknown_terminal=False)
    new=tape_rows(old,packet)
    combined=append_tapes(old,[new],1)
    np.testing.assert_array_equal(combined["terminal"],[True,False,True])
    np.testing.assert_array_equal(combined["features"][:,0],[0,1,-1])
    np.testing.assert_array_equal(combined["state"],[288,288,50])
    np.testing.assert_array_equal(combined["next_winner"],[0,2,4])
    lib=RouteLibrary(*(combined[k] for k in ("features","state","action","next_winner","terminal")),16)
    assert lib.times[0,4]==0 and lib.times[1,4]==2

import numpy as np
import pytest

from analyze import Accumulator, known_start


def test_counts_witnesses_on_same_start_and_omits_initial_path():
    s=0
    a=Accumulator()
    paths={g:None for g in range(16)}
    paths[0]=object()
    for g in (1,2):
        visits=np.zeros(17,int)
        visits[[0,1,2,16]]=1
        edges=np.zeros((17,17),int)
        edges[0,16]=edges[16,1]=edges[1,2]=1
        bins=np.zeros((19,19),int)
        bins[0,0]=4
        paths[g]=(dict(hit=g==2,censored=False,timeout=g!=2,translated=True,rotated=False,single_action=True,
                        visited_bins=1,outside_samples=0,observed_contiguous_path_length=3.,observed_xy_excursion=2.,
                        observed_net_xy=1.,observed_distinct_winners=3,observed_stationary_step_pairs=1,relocation_step_pairs=0,
                        half_peak_footprint_unknown_samples=1,half_peak_footprint_last_observed=False),edges,bins,visits)
    a.history(s,paths)
    summary,matrix=a.summarize()
    assert summary["noninitial_declared"]==15 and summary["noninitial_issued"]==2 and summary["issued_initial"]==1
    assert summary["any_witness"]==2 and summary["hits"]==1 and matrix["unissued"][0].sum()==13
    assert matrix["another_command_witness"][0,1]==1
    assert summary["observed_adjacent_pairs"]==6 and summary["non_silent_ordered_distinct_edges"]==1
    assert summary["motion_by_outcome"]["timeout"]["any_xy"]==1 and summary["silent_samples"]==2


def test_start_binding_rejects_wrong_prefix_and_pose():
    start=dict(seed=20,prefix=[3,4],source=2,repeat=1,signature={"__position":[3,4,5],"__rotation":[6,7,8]})
    trace=[dict(position=[3,4,5],rotation=[6,7,8],dg=[0,0,1])]
    row=dict(issued=True,missing=False,exact_start_verified=True,prefix_seed=20,prefix_actions=[3,4],source=2,repeat=1,trajectory=trace)
    assert known_start(row,start)==[0,0,1]
    with pytest.raises(ValueError,match="history"):
        known_start(dict(row,prefix_actions=[3,3]),start)
    trace[0]["position"][0]=7
    with pytest.raises(ValueError,match="pose"):
        known_start(row,start)
    assert known_start(dict(issued=False,missing=True),None) is None

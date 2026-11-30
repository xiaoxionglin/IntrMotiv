from disjoint_fields import members


def test_seed_reused_by_different_sources_excluded_and_unseen_starts_retained_as_unknown():
    starts={s:[{"seed":10},{"seed":20},{"seed":30}] for s in range(16)}
    starts[5][1]["seed"]=10
    starts[2].pop()
    selected,audit=members(starts,False)
    assert (5,1) not in selected
    assert set(audit["pilot_seeds"])=={10}
    assert set(audit["retained_seeds"])=={20,30}
    assert (2,2) in audit["unidentified_histories"]
    assert len(selected)==30
    pilot,_=members(starts,True)
    assert pilot==[(0,0),(8,0)]

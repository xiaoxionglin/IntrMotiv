import numpy as np

from score_blind_dispatch import dispatch


def test_uniform_dispatch_uses_the_same_command_distribution_for_both_queries():
    initial = np.array([400, 0])
    points = [np.array([[0, 0], [800, 0]])]
    grid = {(0, 0): np.array([initial, points[0][0]]),
            (0, 1): np.array([initial, points[0][1]])}
    rows = dispatch(grid, points, initial)
    assert len(rows) == 2
    assert all(r["own_arrival"] == r["own_first"] == 1 for r in rows)
    assert all(r["blind_arrival"] == r["blind_first"] == 1 and r["draws"] == 2 for r in rows)


def test_hindsight_readout_uses_other_resets_and_prefers_own_command_on_ties():
    from score_blind_dispatch import leave_one_reset_out, select_command

    assert select_command(0, [], [0, 1]) == 0
    selected = select_command(0, [{"first": [1], "reached": [0, 1]}], [0, 1])
    assert selected == 1
    reports = {0: {"mode": [dict(goal=0, choice=0, first=[0], reached=[0], own_arrival=1)]},
               1: {"mode": [dict(goal=0, choice=0, first=[1], reached=[1], own_arrival=0)]}}
    totals = leave_one_reset_out(reports, ["mode"], [0, 1])
    assert totals["mode"] == dict(relabeled_arrival=0, relabeled_first=0, miss_with_witness=1)
    assert reports[0]["mode"][0]["relabeled_command"] == 1
    assert reports[1]["mode"][0]["relabeled_command"] == 0

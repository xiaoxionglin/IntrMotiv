"""Known 3-by-3 split-field atlas checks before applying the scorer to native data."""
import numpy as np

from hpc_runs.first_hit_control.physical_crossings import Atlas, pack_path, pair_score, own_summary
from hpc_runs.intrmotiv_study.spatial_contract import SpatialBounds
from hpc_runs.test_first_hit_trace_analysis import row_for


def atlas():
    labels = np.zeros((3, 3, 3), int)
    labels[1, 0, 1] = 1
    labels[1, 2, 1] = 2
    labels[2, 0, 2] = 1
    labels[1, 1, 1:] = 1
    occupancy = np.ones((3, 3))
    occupancy[0, 1] = 0
    return Atlas(dict(bounds=SpatialBounds(0, 3, 0, 3), occupancy=occupancy, components=labels))


def run(positions, goal, done=False):
    winners = [0] + [None] * (len(positions)-1)
    if not done:
        winners[-1] = goal
    row = row_for(winners, command=goal, positions=[[x,y,0.] for x,y in positions], done=done)
    row["prefix_seed"] = 37
    return pack_path(row, atlas())


def test_positive_grid_exact_times_and_split_component_and_stops():
    own = run([(.5,.5),(1.5,2.5),(1.5,.5),(2.5,.5)],1)
    rival = run([(.5,.5),(2.5,.5)],2)
    assert own["visits"][1] == {2:1, 1:2}
    result = pair_score(own,rival,1,2)
    assert result["limit"] == 1 and result["unequal_stop"]
    assert result["lower"] == result["upper"] == result["mean_observed"] == 1
    own_count = own_summary([(own,1)])
    assert own_count["counts"]["field_before_winner"] == 1
    assert own_count["first_component_counts"] == {"1:2":1}
    assert own_count["counts"]["multiple_components_visited"] == 1


def test_initial_overlap_and_single_field_initial_and_closed_upper_edge():
    own = run([(1.5,1.5),(3.,3.)],1)
    alt = run([(1.5,1.5),(2.5,.5)],2)
    result = pair_score(own,alt,1,2)
    assert result["stratum"] == "initial_both" and result["own_order"] == "tie"
    assert result["lower"] == result["upper"] == 0
    assert atlas().bin_at(3.,3.) == (2,2)
    own = run([(1.5,2.5),(3.,3.)],1)
    alt = run([(1.5,2.5),(2.5,.5)],2)
    assert pair_score(own,alt,1,2)["stratum"] == "initial_target"
    assert own_summary([(own,1)])["counts"]["initial_inside"] == 1


def test_map_unknown_identical_unknown_prefix_terminal_and_unissued():
    own = run([(.5,.5),(.5,1.5),(1.5,2.5)],1,done=True)
    alt = run([(.5,.5),(2.5,.5),(3.5,1.)],2)
    result = pair_score(own,alt,1,2)
    assert result["lower"] == 0 and result["upper"] == 1 and result["mean_observed"] == 1
    assert own["elapsed"] == 3 and own["end"] == 2 and own["terminal"]
    assert own["unmapped"] == alt["outside"] == 1
    assert own_summary([(own,1)])["counts"]["unknown_before_observed_entry"] == 1
    alt = run([(.5,.5),(.5,1.5)],2)
    same = pair_score(own,alt,1,2)
    assert same["equal"] and same["lower"] == same["upper"] == same["mean_observed"] == 0
    assert pair_score(own,None,1,2)["lower"] == -1
    assert pair_score(own,None,1,2)["upper"] == 1


def test_late_field_after_shorter_route_does_not_enter_matched_prefix():
    own = run([(.5,.5),(.5,.5),(1.5,2.5)],1)
    alt = run([(.5,.5),(.5,2.5)],2)
    result = pair_score(own,alt,1,2)
    assert result["own_order"] == result["competitor_order"] == "neither"
    assert result["mean_observed"] == result["entry_observed"] == 0

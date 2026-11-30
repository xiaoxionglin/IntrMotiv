from hpc_runs.first_hit_control.field_option_oracle import classify_options


def test_duplicate_routes_and_one_unknown_give_only_two_distinct_feasible_fields():
    event = {"outcome": "hit", "component": "2", "field_status": "mapped_component"}
    other = {"outcome": "hit", "field_status": "unmapped_bin"}
    counts, unknown, lower, upper = classify_options(
        [event, event, other, {"outcome": "absent_before_command_stop"}], [1,2,3,4])
    assert counts == {1:0,2:2,3:0,4:0}
    assert unknown == {"unmapped_bin": 1}
    assert (lower, upper) == (1, 2)

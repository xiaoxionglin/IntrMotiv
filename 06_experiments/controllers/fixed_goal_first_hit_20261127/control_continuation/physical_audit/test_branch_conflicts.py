from branch_conflicts import classify


def test_untried_action_can_resolve_a_reversal():
    assert classify({0:5,1:6}, {0:6,1:5}, 5) == ("unresolved", True, True)
    assert classify({0:5,1:6,2:5}, {0:6,1:5,2:5}, 5) == ("common_hit_observed", True, True)


def test_action_conflict_needs_a_known_miss_for_every_common_choice():
    assert classify({0:5,1:6,2:6}, {0:6,1:5,3:6,4:6}, 5) == ("different_actions_required", True, True)
    assert classify(dict.fromkeys(range(5),6), {0:5}, 5) == ("one_step_impossible_at_some_start", False, False)

from summarize_belief_variant import command_contrast


def test_visiting_both_regions_does_not_create_an_arrival_effect():
    pair = [dict(choice=0, times=[4, 8], outcome="intended_first"),
            dict(choice=1, times=[8, 4], outcome="intended_first")]
    result = command_contrast([pair])
    assert result["own_arrival"] == result["swapped_arrival"] == 2
    assert result["arrival_gain"] == result["arrival_loss"] == 0
    assert result["own_first"] == result["earlier_when_requested"] == 2


def test_exclusive_command_effect_requires_a_matched_start_for_both_regions():
    exclusive = [dict(choice=0, times=[8, None], outcome="intended_first"),
                 dict(choice=1, times=[None, 8], outcome="intended_first")]
    inside = [dict(choice=0, times=[0, None], outcome="already_inside"),
              dict(choice=1, times=[0, 8], outcome="already_inside")]
    result = command_contrast([exclusive, inside])
    assert result["matched_starts"] == 1
    assert result["arrival_gain"] == 2
    assert result["both_exclusive_to_own_command"] == 1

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


def test_exclude_pilot_only_after_verifying_full_panel():
    import json

    import pytest

    from summarize_belief_variant import summarize

    rows = [dict(mode=mode, choice=choice, times=[4, None] if choice == 0 else [None, 4],
                 outcome="intended_first", target_arrived=True, changed_actions=0, entry_action="graph")
            for mode in ("original", "candidate") for choice in (0, 1)]
    packets = [dict(baseline_parity=True, binding=["release", "", "", goal, seed], rows=rows)
               for goal in range(16) for seed in range(847000, 847004)]
    summary = summarize(json.dumps({"packets": packets}).encode(),
                        exclude=[(0, 847000), (4, 847000), (13, 847000)], per_occurrence=True)
    with pytest.raises(AssertionError):
        summarize(json.dumps({"packets": packets[1:]}).encode(), exclude=[(0, 847000)])
    by_occurrence = summary["command_switch"]["by_occurrence"]
    assert summary["packets"] == 61
    assert summary["pooled"]["candidate"]["eligible"] == 122
    assert by_occurrence["0:0"]["candidate"]["own_only"] == 3
    assert by_occurrence["1:1"]["candidate"]["own_only"] == 4


def test_precision_summary_uses_the_same_eligible_command_set():
    from summarize_belief_variant import tally

    visited = dict(choice=0, times=[16, None], outcome="intended_first", target_arrived=True,
                   changed_actions=1, entry_action="graph", precision={"within100": 0, "within200": 1})
    initial = dict(visited, times=[0, None], outcome="already_inside",
                   precision={"within100": 1, "within200": 1})
    result = tally([visited, initial])
    assert result["eligible"] == 1
    assert result["precision"] == {"within100": 0, "within200": 1}

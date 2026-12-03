from pose_calibration import fold


def test_transition_calibration_holds_out_complete_start_blocks():
    a, b, c = ("a",), ("b",), ("c",)
    result = fold([(32, [(a, 0, b), (a, 0, c)]), (33, [(a, 0, b), (b, 0, c)])],
                  query_block=33, condition_on_previous=False)
    assert (result["queries"], result["known"], result["known_successor"]) == (2, 1, 1)
    assert result["modal_successor"] == result["observed_mass"] == .5

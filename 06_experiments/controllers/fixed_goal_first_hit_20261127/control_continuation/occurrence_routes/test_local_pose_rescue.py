from score_local_pose_rescue import approach_step


def test_intervention_starts_at_first_band_entry():
    assert approach_step([[600, 0], [300, 0], [210, 0]], [0, 0]) == 1
    assert approach_step([[299, 0]], [0, 0]) == 0
    assert approach_step([[600, 0], [301, 0]], [0, 0]) is None

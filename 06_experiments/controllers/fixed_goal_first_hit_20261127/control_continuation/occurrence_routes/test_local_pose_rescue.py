from score_local_pose_rescue import approach_step


def test_intervention_starts_at_first_band_entry():
    assert approach_step([[600, 0], [300, 0], [210, 0]], [0, 0]) == 1
    assert approach_step([[299, 0]], [0, 0]) == 0
    assert approach_step([[600, 0], [301, 0]], [0, 0]) is None


def test_union_of_archives_can_fill_a_missing_approach_action():
    from arrival_events import ArrivalEvents
    from pose_control import PoseModel
    from test_collect_endpoint_replay import tape

    seeds = [tape([400, 250], [1])]
    additional = [tape([250, 100], [3])]
    for archive, expected in ((seeds, 0), (seeds + additional, 1)):
        model = PoseModel(archive)
        _, values = ArrivalEvents(model, archive).solve([[0, 0], [1000, 0]], 0, horizon=2)
        assert values[2, model.index[(4, 0, 0)]] == expected

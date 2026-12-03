from score_native_support import SpatialSupport, path_support


def test_native_support_distinguishes_novel_successor_from_unrecorded_action():
    index = SpatialSupport([dict(position=[[0, 0], [100, 0]], actions=[0])])
    assert index.classify((0, 0), 0, (200, 0)) == "unobserved_successor"
    assert index.classify((0, 0), 1, (100, 0)) == "unobserved_action"
    assert index.classify((100, 0), 0, (0, 0)) == "unknown_cell"
    path = dict(position=[[0, 0], [100, 0], [0, 0]], actions=[0, 0],
                pose_fallback=[False, True], physical=dict(first=0, times=[1, None]))
    result = path_support(path, index)
    assert result["before_region"] == {"graph/observed_at_some_heading": 1}
    assert result["first16"]["fallback/unknown_cell"] == 1

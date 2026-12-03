from rollout import arrival
from score_route_order import score_path


def test_entry_is_attributed_to_the_plan_before_the_action():
    points = [[0, 0], [600, 0]]
    path = dict(position=[[300, 0], [450, 0], [0, 0]], choice=0, actions=[1, 0],
                retrievals=[{"step": 0, "predicted": "rival"}, {"step": 1, "predicted": "target"}])
    path["physical"] = arrival(path, points)
    actual = score_path(path, points)
    assert actual["actual"] == "rival"
    assert actual["lookup_before_entry"] == "rival"
    assert actual["target_arrived"]

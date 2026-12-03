from rollout import arrival
from score_branch_control import summarize_command


def test_arrival_action_is_the_step_before_physical_observation():
    points = [[0, 0], [600, 0]]
    p = dict(position=[[300, 0], [100, 0], [500, 0]], choice=0,
             actions=[1, 2], pose_fallback=[True, False], native_done=True)
    p["physical"] = arrival(p, points)
    outcome = summarize_command(p, points)
    assert outcome["outcome"] == "intended_first"
    assert outcome["entry_action"] == "fallback"
    assert outcome["graph_before_first"] == 0

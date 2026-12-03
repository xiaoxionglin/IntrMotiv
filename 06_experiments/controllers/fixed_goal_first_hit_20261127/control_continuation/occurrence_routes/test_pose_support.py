from pose_support import predecessors, reachable


def test_composition_reaches_a_goal_via_an_overlap_but_blocks_the_rival():
    graph = predecessors(["origin", "bridge", "bad", "entry"], ["bridge", "goal", "entry", "goal"])
    distances = reachable(graph, ["goal"], {"entry"}, horizon=2)
    assert distances == {"goal": 0, "bridge": 1, "origin": 2}
    assert "origin" not in reachable(graph, ["goal"], {"entry"}, horizon=1)

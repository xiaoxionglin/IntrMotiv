from bridge_value import BridgeValue


def test_bridge_counts_all_new_pairs_and_ignores_an_existing_shortcut():
    model = BridgeValue(list("abcdx"), [("a", "b"), ("b", "a"), ("c", "d")])
    assert model.gain("b", "c") == 4
    assert model.gain("c", "d") == 0
    assert model.gain("a", "x") == 2


def test_empty_graph_and_unseen_isolated_state():
    assert BridgeValue([0, 1], []).gain(0, 1) == 1


def test_task_utility_counts_only_paths_that_avoid_the_rival():
    from pose_support import predecessors
    from score_bridge_value import utility

    origin = (4, 0, 0)
    target = (0, 0, 0)
    rival = (8, 0, 0)
    before_rival = (6, 0, 0)
    graph = predecessors([before_rival, origin], [rival, origin])
    graph[target]
    assert utility(graph, [(origin, target), (before_rival, target)],
                   [origin, rival], [[[0, 0], [800, 0]]]).tolist() == [1, 0]

from adaptive_pose import AdaptiveArrivalEvents, AdaptivePose
from test_collect_endpoint_replay import tape


def test_partition_refines_only_near_target_cells():
    points = [[0, 0], [2000, 0]]
    packets = [tape([-15, -5, 6, 493, 506], [0, 1, 2, 3])]
    model = AdaptivePose(packets, points)
    assert model.lookup([-15, 0], 0) != model.lookup([6, 0], 0)
    assert model.lookup([493, 0], 0) == model.lookup([506, 0], 0)


def test_parent_backoff_preserves_witnessed_nearby_action_outcomes():
    points = [[0, 0], [1800, 0]]
    packets = [tape([258, 150], [1]), tape([335, 400], [0])]
    model = AdaptivePose(packets, points)
    live = model.lookup([335, 0], 0)
    exact, flags = AdaptiveArrivalEvents(model, packets).graph(points)
    backoff, _ = AdaptiveArrivalEvents(model, packets, backoff=True).graph(points)
    success = (flags == 0).astype(float)
    assert exact.action_values(success)[live, 1] == 0
    assert backoff.action_values(success)[live, 1] == 1
    assert backoff.action_values(success)[live, 0] == exact.action_values(success)[live, 0] == 0


def test_unseen_child_can_use_the_retained_parent():
    points = [[0, 0], [1800, 0]]
    packets = [tape([258, 150], [1])]
    ordinary = AdaptivePose(packets, points)
    assert ordinary.lookup([335, 0], 0) == -1
    retained = AdaptivePose(packets, points, preserve_parent=True)
    live = retained.lookup([335, 0], 0)
    assert live >= 0
    graph, flags = AdaptiveArrivalEvents(retained, packets, backoff=True).graph(points)
    assert graph.action_values((flags == 0).astype(float))[live, 1] == 1

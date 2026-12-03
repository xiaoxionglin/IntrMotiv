import numpy as np

from arrival_events import ArrivalEvents
from pose_control import PoseModel


def tape(x, a):
    return dict(position=np.column_stack((x, np.zeros(len(x)))),
                rotation=np.zeros((len(x), 2)), actions=a)


def test_same_pose_cell_can_contain_an_arrival_and_a_continuing_transition():
    data = [tape([400, 160], [0]), tape([400, 240, 100], [0, 1])]
    model = PoseModel(data)
    event = ArrivalEvents(model, data)
    points = [[0, 0], [1000, 0]]
    assert model.index[(2, 0, 0)] == model.successors[0] == model.successors[1]
    _, control = model.solve(points, 0, horizon=2)
    graph, values = event.solve(points, 0, horizon=2)
    start = model.index[(4, 0, 0)]
    assert control[1, start] == 0
    assert values[1, start] == .5
    assert values[2, start] == 1
    belief = np.eye(model.size)[start]
    assert event.belief_action(belief, graph, values[0]) == 0


def test_rival_boundary_relabels_only_the_real_entry():
    data = [tape([500, 760, 400, 0], [0, 0, 0]), tape([500, 840], [0])]
    model = PoseModel(data)
    points = [[0, 0], [1000, 0]]
    assert model.successors[0] == model.successors[-1]
    _, control = model.solve(points, 0, horizon=3)
    _, values = ArrivalEvents(model, data).solve(points, 0, horizon=3)
    start = model.index[(5, 0, 0)]
    assert control[3, start] == 0
    assert values[3, start] == .5


def test_heading_support_adds_a_witnessed_endpoint_only_for_a_missing_action():
    from heading_backoff import HeadingBackoff

    observed = tape([400, 400], [1])
    neighbor = tape([400, 160], [0])
    neighbor["rotation"][:, 1] = 15
    packets = [observed, neighbor]
    model = PoseModel(packets)
    origin = model.index[(4, 0, 0)]
    points = [[0, 0], [1000, 0]]
    plain_graph, plain = ArrivalEvents(model, packets).solve(points, 0, horizon=1)
    augmented = ArrivalEvents(model, packets, heading_support=HeadingBackoff(packets))
    graph, values = augmented.solve(points, 0, horizon=1)
    assert plain[1, origin] == 0 and values[1, origin] == 1
    assert plain_graph.counts[origin * 5 + 1] == graph.counts[origin * 5 + 1] == 1
    # Without a physical hit the missing shifted destination cannot support a route.
    other, _ = augmented.solve([[1500, 0], [1000, 0]], 0, horizon=1)
    assert other.successors[other.rows == origin * 5].tolist() == [other.size - 1]


def test_tighter_target_does_not_change_rival_entry():
    data = [tape([400, 160, 900], [0, 0]), tape([400, 840], [1]), tape([400, 60], [2])]
    model = PoseModel(data)
    event = ArrivalEvents(model, data)
    points = [[0, 0], [1000, 0]]
    original, old = event.solve(points, 0, horizon=1)
    tighter, new = event.solve(points, 0, horizon=1, target_radius=100)
    start = model.index[(4, 0, 0)]
    assert original.action_values(old[0])[start, 0] == 1
    assert tighter.action_values(new[0])[start, 0] == 0
    assert tighter.action_values(new[0])[start, 2] == 1
    assert np.count_nonzero(original.successors == model.size + 1) == 1
    assert np.count_nonzero(tighter.successors == model.size + 1) == 2  # Newly eligible origin.

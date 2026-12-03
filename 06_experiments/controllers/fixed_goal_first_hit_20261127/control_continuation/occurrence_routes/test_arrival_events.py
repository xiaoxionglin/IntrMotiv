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

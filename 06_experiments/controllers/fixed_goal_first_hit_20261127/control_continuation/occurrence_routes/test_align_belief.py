import numpy as np

from align_belief import align_belief
from arrival_events import ArrivalEvents
from pose_control import PoseModel
from test_collect_endpoint_replay import tape


def test_graph_and_localization_can_independently_change_the_action():
    base = [tape([800, 400], [0]), tape([600, 0], [1])]
    extra = tape([400, 0], [0])
    old = PoseModel(base)
    new = PoseModel(base + [extra])
    keys = [(8, 0, 0), (6, 0, 0)]
    points = [[0, 0], [1600, 0]]

    def decision(model, data, localization, key):
        events = ArrivalEvents(model, data)
        graph, values = events.solve(points, 0, horizon=2)
        posterior = np.eye(localization.size)[localization.index[key]]
        projected = align_belief(localization.index, model.index)(posterior)
        return events.belief_action(projected, graph, values[1])

    assert decision(old, base, old, keys[0]) == -1
    assert decision(new, base + [extra], old, keys[0]) == 0
    assert decision(old, base, new, keys[1]) == 1


def test_projection_preserves_state_identity_and_leaves_missing_mass_unassigned():
    project = align_belief({"A": 0, "C": 1, "B": 2}, {"B": 0, "A": 1, "D": 2})
    np.testing.assert_array_equal(project(np.array([.2, .5, .3])), [.3, .2, 0])

import numpy as np

from arrival_observer import ArrivalObserver
from pose_belief import PoseBelief
from pose_control import PoseModel
from pose_support import pose_key


def test_joint_readout_distinguishes_endpoints_that_share_a_quantized_pose():
    def tape(xs):
        return dict(position=np.column_stack((xs, np.zeros(2))), rotation=np.zeros((2, 2)),
                    actions=[0], projection_input=np.ones((2, 1)))

    data = [tape([400, 160]), tape([500, 240])]
    graph = PoseModel(data)
    localizer = PoseBelief(data, pose_key, recovery=0)
    observer = ArrivalObserver(graph, data, [[0, 0]])
    start = np.eye(graph.size)[graph.index[(4, 0, 0)]]
    visual = np.eye(graph.size)[graph.index[(2, 0, 0)]]
    _, _, state, event = observer.predict(localizer, visual, start, 0)
    assert state.tolist() == [.5]
    assert event.tolist() == [1.]


def test_metrics_handle_hard_center_and_tied_prediction_scores():
    from score_arrival_observer import metrics

    result = metrics(np.array([True, False, True]), np.array([True, False, False]))
    assert np.isclose(result["average_precision"], .5 + 1/3)
    assert result["confidence"]["0.5"] == {"calls": 1, "true": 1}
    assert metrics(np.array([False]), np.array([True]))["average_precision"] is None

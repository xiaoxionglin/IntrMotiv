import numpy as np

from event_localization import LocalizationTrace, pose_decision
from pose_control import PoseModel


def test_true_pose_diagnoses_wrong_action_without_conflating_model_support():
    tape = dict(position=np.array([[400, 0], [400, 0], [800, 0]]),
                rotation=np.array([[0, 0], [0, 45], [0, 0]]), actions=[0, 1])
    model = PoseModel([tape])
    trace = LocalizationTrace(model)
    belief = np.array([.1, .9, 0.])
    q = np.array([[.9, .1], [.1, .8], [0., 0.]])
    assert pose_decision(q, 0) == 0
    assert pose_decision(q, 2) == pose_decision(q, -1) == -1
    trace.observe([400, 0], 0, belief, q, actual_action=1, fallback=False)
    trace.observe([800, 0], 0, belief, q, actual_action=1, fallback=True)
    trace.observe([1400, 0], 0, belief, q, actual_action=1, fallback=True)
    ranked, unsupported, absent = trace.rows
    assert ranked["status"] == "supported" and ranked["regret"] == .8
    assert ranked["exact_mass"] == .1 and ranked["spatial_mass"] == 1.
    assert unsupported["status"] == "no_route" and unsupported["regret"] == 0.
    assert absent["status"] == "unknown" and "regret" not in absent

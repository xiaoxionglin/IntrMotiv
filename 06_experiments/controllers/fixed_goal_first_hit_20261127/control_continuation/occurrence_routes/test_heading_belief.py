import numpy as np

from heading_backoff import HeadingBackoff
from heading_belief import HeadingBelief
from pose_belief import PoseBelief
from pose_support import pose_key


def test_filter_predicts_a_missing_heading_from_an_adjacent_action_row():
    tape = dict(position=np.array([[400, 0], [500, 0], [400, 0]]),
                rotation=np.zeros((3, 2)), actions=[0, 1],
                projection_input=np.array([[1., 0.], [0., 1.], [1., 0.]]))
    base = PoseBelief([tape], pose_key)
    model = HeadingBelief(base, HeadingBackoff([tape]))
    start, end = model.index[(4, 0, 1)], model.index[(5, 0, 1)]
    emission = model.likelihood(np.array([base.index[(5, 0, 0)]]))
    assert emission[end] == .5
    previous = np.eye(len(model.index))[start]
    assert (model.transitions[0] @ previous)[end] == 1
    assert model.update(emission, previous, 0).argmax() == end
    # Originally witnessed columns keep their exact empirical outcomes.
    observed = np.eye(len(model.index))[base.index[(4, 0, 0)]]
    assert (model.transitions[0] @ observed).argmax() == base.index[(5, 0, 0)]

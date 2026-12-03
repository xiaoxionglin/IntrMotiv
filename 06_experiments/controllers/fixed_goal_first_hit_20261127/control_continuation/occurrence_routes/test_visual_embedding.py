import numpy as np
import torch

from visual_embedding import fit, projection


def test_reconstruction_and_auxiliary_share_the_same_input_and_output_contract():
    x = np.arange(60, dtype=np.float32).reshape(12, 5) / 60
    matrix, center, scale = projection(x, width=4)
    feature = (x @ matrix - center) / scale
    model, trace = fit(feature[:-1], feature[1:], np.arange(11) % 5, auxiliary=True, epochs=1)
    assert model.embed(torch.as_tensor(feature)).shape == (12, 64)
    assert np.isfinite(trace).all()


def test_perfect_inverse_prediction_can_hide_opposite_goal_actions():
    # Two indistinguishable junctions have opposite routes to the goal.
    # The successor's motion cue reveals the action in either junction.
    junctions, actions = np.indices((2, 2))
    origin_view = np.zeros_like(junctions)
    successor_view = origin_view + actions + 1
    pickup = actions == junctions

    assert np.array_equal(successor_view - origin_view - 1, actions)
    assert np.array_equal(pickup.mean(axis=0), [0.5, 0.5])
    assert pickup[junctions[:, 0], junctions[:, 0]].all()

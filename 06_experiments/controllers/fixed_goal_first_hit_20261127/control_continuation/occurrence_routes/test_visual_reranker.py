import numpy as np

from visual_reranker import fit, pair_features


def test_learned_view_difference_unranks_a_high_cosine_impostor():
    query = np.zeros((128, 2), dtype=np.float32)
    reference = np.broadcast_to(np.array([[2., 0.], [0., 2.]], dtype=np.float32), (128, 2, 2))
    cosine = np.broadcast_to(np.array([.99, .95], dtype=np.float32), (128, 2))
    features = pair_features(query, reference, cosine)
    label = np.tile([[0.], [1.]], (128, 1))
    weight, bias = fit(features.reshape(-1, 3), label, epochs=80)
    assert np.argmax(cosine[0]) == 0
    assert np.argmax((features[0] @ weight.T + bias)[:, 0]) == 1

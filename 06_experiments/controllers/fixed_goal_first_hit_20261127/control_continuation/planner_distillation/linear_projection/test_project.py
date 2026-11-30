import numpy as np

from project import affine_projection


def test_projection_matches_direct_unscaled_least_squares_even_with_redundant_columns():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    h = np.column_stack([x, 2 * x + 3, np.ones(len(x)), (x % 3) ** 2])
    y = np.array([0, 0, 1, 1, 2, 2])
    b, intercept, actual, stats = affine_projection(h, y, 3)
    direct = np.column_stack([h, np.ones(len(h))])
    oracle = direct @ np.linalg.lstsq(direct, np.eye(3)[y], rcond=1e-12)[0]
    np.testing.assert_allclose(actual, oracle, atol=1e-12)
    np.testing.assert_allclose(h @ b + intercept, actual, atol=1e-12)
    assert stats["retained_rank"] == 2 and stats["nonconstant"] == 3
    assert np.all(b[2] == 0)


def test_all_constant_features_reduce_to_empirical_class_proportions():
    h = np.broadcast_to([3.0, -4.0], (4, 2))
    y = np.array([0, 0, 1, 2])
    b, intercept, pred, stats = affine_projection(h, y, 3)
    assert np.all(b == 0) and stats["retained_rank"] == 0
    np.testing.assert_array_equal(intercept, [0.5, 0.25, 0.25])
    np.testing.assert_array_equal(h @ b + intercept, pred)

import numpy as np

from simrwmfw.logistic_regression import compute_gradient, lmo, loss


def test_gradient_matches_finite_differences():
    rng = np.random.RandomState(0)
    x, xd, y = rng.randn(5, 3), rng.rand(5, 20), rng.randint(0, 3, 20)
    grad, eps = compute_gradient(x, xd, y), 1e-6
    for i, j in [(0, 0), (2, 1), (4, 2)]:
        d = np.zeros_like(x)
        d[i, j] = eps
        assert np.isclose(grad[i, j], (loss(x + d, xd, y) - loss(x - d, xd, y)) / (2 * eps), atol=1e-6)


def test_loss_is_finite_for_large_weights():
    rng = np.random.RandomState(0)
    x, xd, y = 1e3 * rng.randn(5, 3), rng.rand(5, 20), rng.randint(0, 3, 20)
    assert np.isfinite(loss(x, xd, y))
    assert np.all(np.isfinite(compute_gradient(x, xd, y)))


def test_lmo_returns_the_minimizing_vertex_of_each_l1_ball():
    rng = np.random.RandomState(0)
    o, r = rng.randn(6, 4), 3.0
    v = lmo(o, r)
    assert np.allclose(np.abs(v).sum(axis=0), r)
    for _ in range(200):  # no feasible point does better
        u = rng.randn(6, 4)
        u = r * u / np.abs(u).sum(axis=0)
        assert np.sum(o * v) <= np.sum(o * u) + 1e-12

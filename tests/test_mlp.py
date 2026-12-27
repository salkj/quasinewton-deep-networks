import numpy as np
import pytest

from qnn.mlp import MLP, softmax


def _problem(sizes, activation, l2=0.0, n=7, seed=0):
    rng = np.random.default_rng(seed)
    m = MLP(tuple(sizes), activation, l2)
    theta = m.init(rng) * 0.5 + 0.05 * rng.normal(size=m.n_params)
    X = rng.normal(size=(n, sizes[0]))
    Y = np.eye(sizes[-1])[rng.integers(sizes[-1], size=n)]
    return m, theta, X, Y


def _fd_grad(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


ARCHS = [((4, 3), "sigmoid"), ((4, 5, 3), "sigmoid"), ((4, 5, 6, 3), "tanh"), ((3, 4, 2), "relu")]


@pytest.mark.parametrize("sizes,act", ARCHS)
@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_gradient_matches_finite_differences(sizes, act, l2):
    m, th, X, Y = _problem(sizes, act, l2)
    _, g = m.loss_and_grad(th, X, Y)
    np.testing.assert_allclose(g, _fd_grad(lambda t: m.loss(t, X, Y), th), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("sizes,act", ARCHS)
@pytest.mark.parametrize("l2", [0.0, 0.1])
def test_hvp_matches_finite_difference_hessian(sizes, act, l2):
    m, th, X, Y = _problem(sizes, act, l2)
    H = np.stack([_fd_grad(lambda t, i=i: m.loss_and_grad(t, X, Y)[1][i], th, 1e-5) for i in range(m.n_params)])
    rng = np.random.default_rng(1)
    for _ in range(3):
        v = rng.normal(size=m.n_params)
        np.testing.assert_allclose(m.hvp(th, X, Y, v), H @ v, rtol=1e-4, atol=1e-6)


def test_hvp_is_symmetric_and_linear():
    m, th, X, Y = _problem((5, 6, 6, 3), "sigmoid", 0.01)
    rng = np.random.default_rng(2)
    u, v = rng.normal(size=(2, m.n_params))
    assert u @ m.hvp(th, X, Y, v) == pytest.approx(v @ m.hvp(th, X, Y, u), rel=1e-10)
    np.testing.assert_allclose(m.hvp(th, X, Y, 2 * u + v), 2 * m.hvp(th, X, Y, u) + m.hvp(th, X, Y, v), atol=1e-12)


def test_gradient_is_of_the_mean_loss():
    """Regression: the notebook back-propagated (p - y) without dividing by n."""
    m, th, X, Y = _problem((4, 3), "sigmoid", n=50)
    _, g_all = m.loss_and_grad(th, X, Y)
    _, g_dup = m.loss_and_grad(th, np.vstack([X, X]), np.vstack([Y, Y]))
    np.testing.assert_allclose(g_all, g_dup, atol=1e-12)


def test_pack_unpack_roundtrip():
    m = MLP((5, 4, 3))
    th = np.arange(m.n_params, dtype=float)
    np.testing.assert_array_equal(m.pack(m.unpack(th)), th)
    assert m.n_params == 5 * 4 + 4 + 4 * 3 + 3


def test_softmax_is_stable():
    p = softmax(np.array([[1000.0, 0.0, -1000.0]]))
    assert np.all(np.isfinite(p)) and p.sum() == pytest.approx(1.0)


def test_init_is_seeded():
    m = MLP((10, 5, 2))
    a = m.init(np.random.default_rng(3))
    np.testing.assert_array_equal(a, m.init(np.random.default_rng(3)))
    assert not np.array_equal(a, m.init(np.random.default_rng(4)))


def test_bad_inputs():
    with pytest.raises(ValueError):
        MLP((3,))
    with pytest.raises(ValueError):
        MLP((3, 2), activation="swish")
    with pytest.raises(ValueError):
        MLP((3, 2)).unpack(np.zeros(3))

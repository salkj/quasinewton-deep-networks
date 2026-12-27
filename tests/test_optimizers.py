import numpy as np
import pytest
from scipy.optimize import minimize

from qnn import optimizers as O
from qnn.linesearch import armijo, strong_wolfe
from qnn.mlp import MLP
from qnn.oracle import mlp_oracle, quadratic_oracle, rosenbrock_oracle


def _spd(n, cond=50.0, seed=0):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return Q @ np.diag(np.geomspace(1, cond, n)) @ Q.T, rng.normal(size=n)


# ----------------------------------------------------------------- line searches
@pytest.mark.parametrize("x0", [np.array([-1.2, 1.0]), np.array([2.0, -1.0, 0.5])])
def test_strong_wolfe_conditions_hold(x0):
    o = rosenbrock_oracle()
    f0, g0 = o.f_and_g(x0)
    p = -g0
    r = strong_wolfe(o, x0, p, f0, g0, alpha0=1.0, c1=1e-4, c2=0.9)
    assert r.success
    f1, g1 = o.f_and_g(x0 + r.alpha * p)
    assert f1 <= f0 + 1e-4 * r.alpha * (g0 @ p)
    assert abs(g1 @ p) <= 0.9 * abs(g0 @ p)
    np.testing.assert_allclose(r.g, g1)


def test_armijo_sufficient_decrease_and_rejects_ascent():
    o = rosenbrock_oracle()
    x = np.array([-1.2, 1.0])
    f0, g0 = o.f_and_g(x)
    r = armijo(o, x, -g0, f0, g0)
    assert r.success and o.f(x - r.alpha * g0) <= f0 - 1e-4 * r.alpha * (g0 @ g0)
    with pytest.raises(ValueError):
        armijo(o, x, g0, f0, g0)


# ----------------------------------------------------------------- CG
def test_cg_solves_spd_system_in_about_n_iterations():
    A, b = _spd(12)
    res = O.truncated_cg(lambda v: A @ v, -b, tol=1e-10, max_iter=14)  # n plus slack for rounding
    np.testing.assert_allclose(A @ res.p, b, atol=1e-8)
    assert res.reason == "converged"
    assert res.model_value == pytest.approx(-b @ res.p + 0.5 * res.p @ A @ res.p)


def test_cg_does_not_mutate_gradient():
    """Regression: the notebook's `r = cGrad; r += a*Bd` overwrote the gradient."""
    A, b = _spd(6)
    g = b.copy()
    O.truncated_cg(lambda v: A @ v, g, tol=1e-12, max_iter=6)
    np.testing.assert_array_equal(g, b)


def test_cg_negative_curvature_line_search_variant():
    A = np.diag([-1.0, 2.0])
    g = np.array([1.0, 1.0])
    res = O.truncated_cg(lambda v: A @ v, g, tol=1e-12, max_iter=5)
    assert res.reason == "neg_curvature"
    assert g @ res.p < 0  # still a descent direction


@pytest.mark.parametrize("radius", [0.01, 0.5, 100.0])
def test_steihaug_respects_trust_region(radius):
    A, b = _spd(8)
    res = O.truncated_cg(lambda v: A @ v, -b, tol=1e-12, max_iter=50, radius=radius)
    assert np.linalg.norm(res.p) <= radius * (1 + 1e-9)
    newton = np.linalg.solve(A, b)
    if np.linalg.norm(newton) < radius:
        np.testing.assert_allclose(res.p, newton, atol=1e-8)
    else:
        assert np.linalg.norm(res.p) == pytest.approx(radius)
    assert res.model_value == pytest.approx(-b @ res.p + 0.5 * res.p @ A @ res.p)


def test_steihaug_negative_curvature_hits_boundary():
    A = np.diag([-1.0, 1.0])
    res = O.truncated_cg(lambda v: A @ v, np.array([1.0, 0.0]), tol=1e-12, max_iter=5, radius=2.0)
    assert res.reason == "neg_curvature"
    assert np.linalg.norm(res.p) == pytest.approx(2.0)


# ----------------------------------------------------------------- L-BFGS
def _bfgs_inverse(S, Y):
    n = S[0].size
    H = (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1]) * np.eye(n)
    for s, y in zip(S, Y, strict=True):
        rho = 1.0 / (y @ s)
        V = np.eye(n) - rho * np.outer(y, s)
        H = V.T @ H @ V + rho * np.outer(s, s)
    return H


def test_two_loop_equals_explicit_bfgs_inverse():
    rng = np.random.default_rng(0)
    A, _ = _spd(7)
    S = [rng.normal(size=7) for _ in range(4)]
    Y = [A @ s for s in S]
    g = rng.normal(size=7)
    np.testing.assert_allclose(O.two_loop(g, S, Y), _bfgs_inverse(S, Y) @ g, rtol=1e-10)


def test_lbfgs_keeps_exactly_m_pairs():
    """Regression: the notebook deleted when len >= M, keeping only M - 1."""
    opt = O.LBFGS(m=3)
    o = rosenbrock_oracle()
    x = np.array([-1.2, 1.0, 0.5, 0.3])
    for _ in range(10):
        x, _ = opt.step(x, o)
    assert len(opt.S) == 3


# ----------------------------------------------------------------- convergence
@pytest.mark.parametrize(
    "opt,iters",
    [(O.LBFGS(m=5), 200), (O.NewtonCG(max_cg=10), 100), (O.SteihaugTR(radius=0.5, max_cg=10), 200)],
)
def test_converges_to_rosenbrock_minimum(opt, iters):
    o = rosenbrock_oracle()
    x = np.array([-1.2, 1.0, -0.5, 0.8])
    for _ in range(iters):
        x, _ = opt.step(x, o)
    ref = minimize(lambda z: o.fun(z), x0=np.array([-1.2, 1.0, -0.5, 0.8]), jac=lambda z: o.fun_grad(z)[1]).x
    np.testing.assert_allclose(x, ref, atol=1e-4)
    np.testing.assert_allclose(x, np.ones(4), atol=1e-4)


def test_newton_cg_solves_quadratic_in_one_step():
    A, b = _spd(10)
    o = quadratic_oracle(A, b)
    x, info = O.NewtonCG(max_cg=20, forcing=1e-10).step(np.zeros(10), o)
    np.testing.assert_allclose(x, np.linalg.solve(A, b), atol=1e-6)
    assert info["alpha"] == 1.0


@pytest.mark.parametrize("kind", ["gd", "adam", "lbfgs", "newton_cg", "steihaug_tr"])
def test_every_optimizer_reduces_network_loss(kind):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    Y = np.eye(3)[(X[:, 0] > 0).astype(int) + (X[:, 1] > 0).astype(int)]
    m = MLP((6, 8, 3), "tanh", 1e-4)
    th = m.init(np.random.default_rng(1))
    o = mlp_oracle(m, X, Y)
    f0 = o.f(th)
    opt = O.make(kind, **({"lr": 0.05} if kind == "adam" else {}))
    for _ in range(30):
        th, _ = opt.step(th, o)
    assert o.f(th) < 0.7 * f0
    assert o.counter.cost > 0


def test_unknown_optimizer():
    with pytest.raises(ValueError):
        O.make("sgd_with_vibes")


@pytest.mark.parametrize("kind", ["gd", "lbfgs", "newton_cg"])
def test_stationary_point_is_a_no_op(kind):
    A, _ = _spd(4)
    x, info = O.make(kind).step(np.zeros(4), quadratic_oracle(A, np.zeros(4)))  # grad(0) == 0
    np.testing.assert_array_equal(x, np.zeros(4))
    assert info["alpha"] == 0.0


def test_strong_wolfe_survives_a_linear_direction():
    """Regression: zoom was entered with lo == hi at alpha_max and divided by zero."""
    from qnn.oracle import Oracle

    o = Oracle(fun=lambda x: float(-x[0]), fun_grad=lambda x: (float(-x[0]), np.array([-1.0])))
    r = strong_wolfe(o, np.zeros(1), np.ones(1), 0.0, np.array([-1.0]), alpha_max=50.0)
    assert r.alpha == 50.0 and not r.success


def test_steihaug_stationary_point_keeps_radius():
    A, _ = _spd(4)
    opt = O.SteihaugTR(radius=1.0)
    for _ in range(3):
        x, _ = opt.step(np.zeros(4), quadratic_oracle(A, np.zeros(4)))
    assert opt.radius == 1.0 and not np.any(x)

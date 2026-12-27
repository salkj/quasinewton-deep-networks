"""First- and second-order optimisers over a flat parameter vector.

Every optimiser implements ``step(x, oracle) -> (x_new, info)``. In the stochastic
setting the caller passes a fresh mini-batch oracle each iteration; curvature pairs
for L-BFGS are always formed from gradients on the *same* batch, so that ``y`` measures
curvature rather than sampling noise (Schraudolph et al., 2007).

Differences from the 2018 notebook (see README for the full list):

* all layers are optimised jointly over one parameter vector instead of layer by layer
  with stale back-propagated deltas;
* CG no longer mutates the gradient in place (``r = cGrad; r += ...`` aliased the two
  arrays and corrupted every Hessian-vector product after the first);
* L-BFGS checks the curvature condition ``s^T y > 0`` instead of ``sum(y) != 0``, keeps
  exactly ``m`` pairs and never materialises an ``n x n`` identity matrix;
* the Steihaug trust region uses the exact quadratic model value from CG rather than a
  finite-difference estimate with an inconsistently scaled gradient.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .linesearch import armijo, strong_wolfe
from .oracle import Oracle

Array = np.ndarray


class Optimizer:
    name = "base"

    def step(self, x: Array, oracle: Oracle) -> tuple[Array, dict]:
        raise NotImplementedError


# --------------------------------------------------------------------------- first order
@dataclass
class GradientDescent(Optimizer):
    """Gradient descent with a fixed step or Armijo backtracking."""

    lr: float = 0.1
    line_search: str = "armijo"  # "armijo" | "none"
    name: str = "gd"

    def step(self, x, oracle):
        f, g = oracle.f_and_g(x)
        if self.line_search == "none":
            return x - self.lr * g, {"f": f, "alpha": self.lr}
        if not np.any(g):
            return x, {"f": f, "alpha": 0.0, "stationary": True}
        ls = armijo(oracle, x, -g, f, g, alpha0=self.lr)
        return x - ls.alpha * g, {"f": f, "alpha": ls.alpha, "ls_ok": ls.success}


@dataclass
class Adam(Optimizer):
    """Adam (Kingma & Ba, 2015): a tuned first-order baseline the notebook lacked."""

    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    name: str = "adam"
    _m: Array | None = field(default=None, repr=False)
    _v: Array | None = field(default=None, repr=False)
    _t: int = field(default=0, repr=False)

    def step(self, x, oracle):
        f, g = oracle.f_and_g(x)
        if self._m is None:
            self._m, self._v = np.zeros_like(x), np.zeros_like(x)
        self._t += 1
        self._m = self.beta1 * self._m + (1 - self.beta1) * g
        self._v = self.beta2 * self._v + (1 - self.beta2) * g * g
        mhat = self._m / (1 - self.beta1**self._t)
        vhat = self._v / (1 - self.beta2**self._t)
        return x - self.lr * mhat / (np.sqrt(vhat) + self.eps), {"f": f, "alpha": self.lr}


# --------------------------------------------------------------------------- L-BFGS
def two_loop(g: Array, S: list[Array], Y: list[Array]) -> Array:
    """Return ``H_k g`` for the L-BFGS inverse-Hessian approximation (N&W Alg. 7.4).

    ``S`` and ``Y`` are ordered oldest first. ``H_0 = gamma I`` with
    ``gamma = s^T y / y^T y`` of the newest pair.
    """
    if not S:
        return g.copy()
    q = g.copy()
    rhos = [1.0 / float(y @ s) for s, y in zip(S, Y, strict=True)]
    alphas = []
    for s, y, rho in zip(reversed(S), reversed(Y), reversed(rhos), strict=True):
        a = rho * float(s @ q)
        alphas.append(a)
        q -= a * y
    gamma = float(S[-1] @ Y[-1]) / float(Y[-1] @ Y[-1])
    r = gamma * q
    for s, y, rho, a in zip(S, Y, rhos, reversed(alphas), strict=True):
        b = rho * float(y @ r)
        r += s * (a - b)
    return r


@dataclass
class LBFGS(Optimizer):
    m: int = 10
    line_search: str = "wolfe"  # "wolfe" | "armijo"
    curvature_eps: float = 1e-10
    name: str = "lbfgs"
    S: deque = field(default=None, repr=False)
    Y: deque = field(default=None, repr=False)
    n_skipped: int = 0

    def __post_init__(self):
        self.S = deque(maxlen=self.m)
        self.Y = deque(maxlen=self.m)

    def step(self, x, oracle):
        f, g = oracle.f_and_g(x)
        if not np.any(g):
            return x, {"f": f, "alpha": 0.0, "stationary": True}
        p = -two_loop(g, list(self.S), list(self.Y))
        if g @ p >= 0:  # can happen with stochastic pairs; restart from steepest descent
            self.S.clear()
            self.Y.clear()
            p = -g
        alpha0 = 1.0 if self.S else min(1.0, 1.0 / max(np.linalg.norm(g), 1e-12))
        if self.line_search == "wolfe":
            ls = strong_wolfe(oracle, x, p, f, g, alpha0=alpha0)
        else:
            ls = armijo(oracle, x, p, f, g, alpha0=alpha0)
        if ls.alpha == 0.0:
            return x, {"f": f, "alpha": 0.0, "ls_ok": False}
        x_new = x + ls.alpha * p
        g_new = ls.g if ls.g is not None else oracle.f_and_g(x_new)[1]
        s, y = x_new - x, g_new - g
        sy = float(s @ y)
        if sy > self.curvature_eps * np.linalg.norm(s) * np.linalg.norm(y):
            self.S.append(s)
            self.Y.append(y)
        else:
            self.n_skipped += 1
        return x_new, {"f": f, "alpha": ls.alpha, "ls_ok": ls.success, "mem": len(self.S)}


# --------------------------------------------------------------------------- Newton-CG
@dataclass
class CGResult:
    p: Array
    iters: int
    reason: str  # "converged" | "neg_curvature" | "boundary" | "maxiter"
    model_value: float  # g^T p + 0.5 p^T H p


def truncated_cg(
    hvp,
    g: Array,
    tol: float,
    max_iter: int,
    radius: float | None = None,
) -> CGResult:
    """Approximately solve ``H p = -g`` by CG.

    With ``radius=None`` this is the line-search Newton-CG inner loop (N&W Alg. 7.1):
    on negative curvature it returns the current iterate (or ``-g`` on the first
    iteration). With a radius it is Steihaug's method (N&W Alg. 7.2) and stays inside
    the trust region. Never modifies ``g``.
    """
    z = np.zeros_like(g)
    r = g.copy()
    d = -r
    rr = float(r @ r)
    # track the model value m(z) = g^T z + 0.5 z^T H z incrementally
    mval = 0.0
    if np.sqrt(rr) < tol:
        return CGResult(z, 0, "converged", 0.0)
    for j in range(max_iter):
        Hd = hvp(d)
        dHd = float(d @ Hd)
        if dHd <= 0:
            if radius is None:
                if j == 0:
                    p = -g.copy()
                    return CGResult(p, j, "neg_curvature", float(g @ p + 0.5 * dHd))
                return CGResult(z, j, "neg_curvature", mval)
            tau = _to_boundary(z, d, radius)
            p = z + tau * d
            return CGResult(p, j, "neg_curvature", mval + tau * float(r @ d) + 0.5 * tau * tau * dHd)
        a = rr / dHd
        z_new = z + a * d
        if radius is not None and np.linalg.norm(z_new) >= radius:
            tau = _to_boundary(z, d, radius)
            p = z + tau * d
            return CGResult(p, j + 1, "boundary", mval + tau * float(r @ d) + 0.5 * tau * tau * dHd)
        # m(z + a d) - m(z) = a r^T d + 0.5 a^2 d^T H d  (r = grad of model at z)
        mval += a * float(r @ d) + 0.5 * a * a * dHd
        z = z_new
        r = r + a * Hd
        rr_new = float(r @ r)
        if np.sqrt(rr_new) < tol:
            return CGResult(z, j + 1, "converged", mval)
        d = -r + (rr_new / rr) * d
        rr = rr_new
    return CGResult(z, max_iter, "maxiter", mval)


def _to_boundary(z: Array, d: Array, radius: float) -> float:
    """Positive ``tau`` with ``||z + tau d|| = radius``."""
    a = float(d @ d)
    if a == 0.0:
        return 0.0
    b = 2.0 * float(z @ d)
    c = float(z @ z) - radius * radius
    return (-b + np.sqrt(max(b * b - 4 * a * c, 0.0))) / (2 * a)


def _forcing(forcing: float | None, gnorm: float) -> float:
    return min(0.5, np.sqrt(gnorm)) if forcing is None else forcing


@dataclass
class NewtonCG(Optimizer):
    """Line-search Newton-CG.

    ``forcing=None`` uses the superlinear forcing sequence ``eta = min(0.5, sqrt||g||)``
    (N&W eq. 7.3); a float fixes the relative CG tolerance instead.
    """

    max_cg: int = 50
    forcing: float | None = None
    name: str = "newton_cg"

    def step(self, x, oracle):
        f, g = oracle.f_and_g(x)
        gn = float(np.linalg.norm(g))
        if gn == 0.0:
            return x, {"f": f, "alpha": 0.0, "stationary": True}
        cg = truncated_cg(lambda v: oracle.hvp(x, v), g, tol=_forcing(self.forcing, gn) * gn, max_iter=self.max_cg)
        p = cg.p
        if g @ p >= 0:
            p = -g
        ls = armijo(oracle, x, p, f, g, alpha0=1.0)
        return x + ls.alpha * p, {"f": f, "alpha": ls.alpha, "cg_iters": cg.iters, "cg_reason": cg.reason}


@dataclass
class SteihaugTR(Optimizer):
    """Trust-region Newton-CG (Steihaug) with the standard radius update (N&W Alg. 4.1)."""

    radius: float = 1.0
    max_radius: float = 100.0
    eta: float = 0.1  # accept step if actual/predicted reduction > eta
    max_cg: int = 50
    forcing: float | None = None
    name: str = "steihaug_tr"

    def step(self, x, oracle):
        f, g = oracle.f_and_g(x)
        gn = float(np.linalg.norm(g))
        if gn == 0.0:
            return x, {"f": f, "radius": self.radius, "rho": 0.0, "accepted": False, "stationary": True}
        cg = truncated_cg(
            lambda v: oracle.hvp(x, v), g, tol=_forcing(self.forcing, gn) * gn, max_iter=self.max_cg, radius=self.radius
        )
        p = cg.p
        pred = -cg.model_value
        if pred <= 0:
            self.radius *= 0.25
            return x, {"f": f, "radius": self.radius, "rho": 0.0, "accepted": False, "cg_iters": cg.iters}
        f_new = oracle.f(x + p)
        rho = (f - f_new) / pred if np.isfinite(f_new) else -np.inf
        pn = float(np.linalg.norm(p))
        if rho < 0.25:
            self.radius = 0.25 * pn if pn > 0 else 0.25 * self.radius
        elif rho > 0.75 and abs(pn - self.radius) <= 1e-8 * max(1.0, self.radius):
            self.radius = min(2.0 * self.radius, self.max_radius)
        accepted = rho > self.eta
        return (x + p if accepted else x), {
            "f": f,
            "radius": self.radius,
            "rho": float(rho),
            "accepted": bool(accepted),
            "cg_iters": cg.iters,
            "cg_reason": cg.reason,
        }


REGISTRY = {
    "gd": GradientDescent,
    "adam": Adam,
    "lbfgs": LBFGS,
    "newton_cg": NewtonCG,
    "steihaug_tr": SteihaugTR,
}


def make(kind: str, **kwargs) -> Optimizer:
    try:
        return REGISTRY[kind](**kwargs)
    except KeyError:
        raise ValueError(f"unknown optimiser {kind!r}; choose from {sorted(REGISTRY)}") from None

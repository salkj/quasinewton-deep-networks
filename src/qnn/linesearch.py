"""Line searches (Nocedal & Wright, *Numerical Optimization*, 2nd ed., ch. 3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .oracle import Oracle

Array = np.ndarray


@dataclass
class LineSearchResult:
    alpha: float
    f: float
    g: Array | None  # gradient at the accepted point, when the search computed it
    success: bool


def armijo(
    oracle: Oracle,
    x: Array,
    p: Array,
    f0: float,
    g0: Array,
    alpha0: float = 1.0,
    c1: float = 1e-4,
    shrink: float = 0.5,
    max_iter: int = 40,
) -> LineSearchResult:
    """Backtracking until ``f(x + a p) <= f(x) + c1 a g^T p``.

    Unlike the notebook version this evaluates ``f(x)`` once, not once per trial.
    """
    slope = float(g0 @ p)
    if slope >= 0:
        raise ValueError("p is not a descent direction")
    a = alpha0
    for _ in range(max_iter):
        fa = oracle.f(x + a * p)
        if np.isfinite(fa) and fa <= f0 + c1 * a * slope:
            return LineSearchResult(a, fa, None, True)
        a *= shrink
    return LineSearchResult(0.0, f0, g0, False)


def _cubic_min(a, fa, da, b, fb, db):
    """Minimiser of the cubic interpolating (a, fa, da), (b, fb, db), or None."""
    if a == b:
        return None
    d1 = da + db - 3.0 * (fa - fb) / (a - b)
    rad = d1 * d1 - da * db
    if rad < 0:
        return None
    d2 = np.sign(b - a) * np.sqrt(rad)
    t = b - (b - a) * (db + d2 - d1) / (db - da + 2.0 * d2)
    return t if np.isfinite(t) else None


def strong_wolfe(
    oracle: Oracle,
    x: Array,
    p: Array,
    f0: float,
    g0: Array,
    alpha0: float = 1.0,
    c1: float = 1e-4,
    c2: float = 0.9,
    alpha_max: float = 50.0,
    max_iter: int = 30,
) -> LineSearchResult:
    """Strong-Wolfe search (N&W Algorithms 3.5 and 3.6).

    Guarantees ``s^T y > 0`` for the accepted step, which keeps the (L-)BFGS
    approximation positive definite.
    """
    d0 = float(g0 @ p)
    if d0 >= 0:
        raise ValueError("p is not a descent direction")

    def phi(a):
        f, g = oracle.f_and_g(x + a * p)
        return f, float(g @ p), g

    def zoom(lo, f_lo, d_lo, hi, f_hi, d_hi):
        for _ in range(max_iter):
            a = _cubic_min(lo, f_lo, d_lo, hi, f_hi, d_hi)
            left, right = min(lo, hi), max(lo, hi)
            margin = 0.1 * (right - left)
            if a is None or not (left + margin <= a <= right - margin):
                a = 0.5 * (lo + hi)
            fa, da, ga = phi(a)
            if not np.isfinite(fa) or fa > f0 + c1 * a * d0 or fa >= f_lo:
                hi, f_hi, d_hi = a, fa, da
            else:
                if abs(da) <= -c2 * d0:
                    return LineSearchResult(a, fa, ga, True)
                if da * (hi - lo) >= 0:
                    hi, f_hi, d_hi = lo, f_lo, d_lo
                lo, f_lo, d_lo = a, fa, da
        # fall back to the best sufficient-decrease point found
        if lo > 0:
            f_lo2, _, g_lo = phi(lo)
            return LineSearchResult(lo, f_lo2, g_lo, False)
        return LineSearchResult(0.0, f0, g0, False)

    a_prev, f_prev, d_prev = 0.0, f0, d0
    a = alpha0
    for i in range(max_iter):
        fa, da, ga = phi(a)
        if not np.isfinite(fa) or fa > f0 + c1 * a * d0 or (i > 0 and fa >= f_prev):
            return zoom(a_prev, f_prev, d_prev, a, fa, da)
        if abs(da) <= -c2 * d0:
            return LineSearchResult(a, fa, ga, True)
        if da >= 0:
            return zoom(a, fa, da, a_prev, f_prev, d_prev)
        if a >= alpha_max:
            # sufficient decrease holds but the curvature condition cannot be met within
            # alpha_max (e.g. a nearly linear direction): accept the longest step
            return LineSearchResult(a, fa, ga, False)
        a_prev, f_prev, d_prev = a, fa, da
        a = min(2.0 * a, alpha_max)
    return LineSearchResult(a_prev, f_prev, None, False)

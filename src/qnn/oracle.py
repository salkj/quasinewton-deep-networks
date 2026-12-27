"""Objective oracles with cost accounting.

An :class:`Oracle` exposes ``f``, ``f_and_g`` and ``hvp`` for a fixed objective
(e.g. the loss on one mini-batch) and counts every call, so that optimisers can be
compared at equal *computational cost* rather than equal iteration count. Iterations
of Newton-CG can cost hundreds of gradient evaluations, so iteration counts alone
are misleading.

Cost units (per sample in the batch): a loss evaluation = 1 forward pass,
a gradient = 3 (forward + backward, backward ~ 2 forwards), a Hessian-vector
product = 6 (forward + backward + R-forward + R-backward).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

Array = np.ndarray

COST_F, COST_G, COST_HV = 1.0, 3.0, 6.0


@dataclass
class Counter:
    n_f: int = 0
    n_g: int = 0
    n_hv: int = 0
    cost: float = 0.0  # in sample-forward-pass units

    def snapshot(self) -> dict:
        return {"n_f": self.n_f, "n_g": self.n_g, "n_hv": self.n_hv, "cost": self.cost}


@dataclass
class Oracle:
    fun: Callable[[Array], float]
    fun_grad: Callable[[Array], tuple[float, Array]]
    hess_vec: Callable[[Array, Array], Array] | None = None
    batch_size: int = 1
    counter: Counter = field(default_factory=Counter)

    def f(self, x: Array) -> float:
        self.counter.n_f += 1
        self.counter.cost += COST_F * self.batch_size
        return self.fun(x)

    def f_and_g(self, x: Array) -> tuple[float, Array]:
        self.counter.n_g += 1
        self.counter.cost += COST_G * self.batch_size
        return self.fun_grad(x)

    def hvp(self, x: Array, v: Array) -> Array:
        if self.hess_vec is None:
            raise NotImplementedError("this oracle has no Hessian-vector product")
        self.counter.n_hv += 1
        self.counter.cost += COST_HV * self.batch_size
        return self.hess_vec(x, v)


def mlp_oracle(model, X: Array, Y: Array, counter: Counter | None = None) -> Oracle:
    return Oracle(
        fun=lambda th: model.loss(th, X, Y),
        fun_grad=lambda th: model.loss_and_grad(th, X, Y),
        hess_vec=lambda th, v: model.hvp(th, X, Y, v),
        batch_size=X.shape[0],
        counter=counter if counter is not None else Counter(),
    )


def quadratic_oracle(A: Array, b: Array, counter: Counter | None = None) -> Oracle:
    """``f(x) = 0.5 x^T A x - b^T x``; used in tests."""
    return Oracle(
        fun=lambda x: float(0.5 * x @ A @ x - b @ x),
        fun_grad=lambda x: (float(0.5 * x @ A @ x - b @ x), A @ x - b),
        hess_vec=lambda x, v: A @ v,
        counter=counter if counter is not None else Counter(),
    )


def rosenbrock_oracle(counter: Counter | None = None) -> Oracle:
    def f(x):
        return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))

    def g(x):
        gr = np.zeros_like(x)
        gr[:-1] = -400.0 * x[:-1] * (x[1:] - x[:-1] ** 2) - 2.0 * (1 - x[:-1])
        gr[1:] += 200.0 * (x[1:] - x[:-1] ** 2)
        return f(x), gr

    def hv(x, v):
        n = x.size
        H = np.zeros((n, n))
        i = np.arange(n - 1)
        H[i, i] += 1200.0 * x[:-1] ** 2 - 400.0 * x[1:] + 2.0
        H[i + 1, i + 1] += 200.0
        H[i, i + 1] = H[i + 1, i] = -400.0 * x[:-1]
        return H @ v

    return Oracle(f, g, hv, counter=counter if counter is not None else Counter())

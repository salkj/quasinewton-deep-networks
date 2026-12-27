"""A fully connected softmax classifier with exact gradients and Hessian-vector products.

All parameters live in one flat vector so that the optimisers in :mod:`qnn.optimizers`
can treat training as an ordinary unconstrained minimisation problem over ``R^n``.

The Hessian-vector product is computed exactly with Pearlmutter's R-operator
(one extra forward and backward pass), not by finite differences of the gradient.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Array = np.ndarray


# --------------------------------------------------------------------------- activations
def _sigmoid(z: Array) -> Array:
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def _act(name: str, z: Array) -> tuple[Array, Array, Array]:
    """Return ``f(z), f'(z), f''(z)`` for the named activation."""
    if name == "sigmoid":
        s = _sigmoid(z)
        d1 = s * (1.0 - s)
        return s, d1, d1 * (1.0 - 2.0 * s)
    if name == "tanh":
        t = np.tanh(z)
        d1 = 1.0 - t * t
        return t, d1, -2.0 * t * d1
    if name == "relu":
        pos = (z > 0).astype(z.dtype)
        return z * pos, pos, np.zeros_like(z)
    raise ValueError(f"unknown activation {name!r}")


def softmax(z: Array) -> Array:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# --------------------------------------------------------------------------- model
@dataclass(frozen=True)
class MLP:
    """``sizes = [n_in, h_1, ..., n_classes]``; hidden layers use ``activation``.

    The loss is the mean cross-entropy over the batch plus ``0.5 * l2 * ||W||^2``
    (biases are not regularised).
    """

    sizes: tuple[int, ...]
    activation: str = "sigmoid"
    l2: float = 0.0

    def __post_init__(self) -> None:
        if len(self.sizes) < 2:
            raise ValueError("need at least an input and an output size")
        _act(self.activation, np.zeros(1))  # validate name

    # ---- parameter packing
    @property
    def shapes(self) -> list[tuple[tuple[int, int], tuple[int]]]:
        return [((a, b), (b,)) for a, b in zip(self.sizes[:-1], self.sizes[1:], strict=True)]

    @property
    def n_params(self) -> int:
        return sum(a * b + b for (a, b), _ in self.shapes)

    def unpack(self, theta: Array) -> list[tuple[Array, Array]]:
        if theta.shape != (self.n_params,):
            raise ValueError(f"expected parameter vector of length {self.n_params}, got {theta.shape}")
        out, i = [], 0
        for (a, b), _ in self.shapes:
            W = theta[i : i + a * b].reshape(a, b)
            i += a * b
            bias = theta[i : i + b]
            i += b
            out.append((W, bias))
        return out

    @staticmethod
    def pack(params: list[tuple[Array, Array]]) -> Array:
        return np.concatenate([np.concatenate([W.ravel(), b.ravel()]) for W, b in params])

    def init(self, rng: np.random.Generator) -> Array:
        """Glorot-uniform weights, zero biases.

        (The 2018 notebook used N(0, 1) weights, which saturates sigmoid units
        immediately for 784 inputs.)
        """
        params = []
        for (a, b), _ in self.shapes:
            gain = 4.0 if self.activation == "sigmoid" else 1.0
            lim = gain * np.sqrt(6.0 / (a + b))
            params.append((rng.uniform(-lim, lim, size=(a, b)), np.zeros(b)))
        return self.pack(params)

    # ---- forward / backward
    def _forward(self, theta: Array, X: Array):
        params = self.unpack(theta)
        acts, d1s, d2s, zs = [X], [], [], []
        a = X
        for li, (W, b) in enumerate(params):
            z = a @ W + b
            zs.append(z)
            if li < len(params) - 1:
                a, d1, d2 = _act(self.activation, z)
                d1s.append(d1)
                d2s.append(d2)
                acts.append(a)
        p = softmax(zs[-1])
        return params, acts, d1s, d2s, zs, p

    def _loss_from(self, params, p: Array, Y: Array) -> float:
        n = Y.shape[0]
        logp = np.log(np.clip(p, np.finfo(p.dtype).tiny, None))
        ce = -np.sum(Y * logp) / n
        reg = 0.5 * self.l2 * sum(np.sum(W * W) for W, _ in params) if self.l2 else 0.0
        return float(ce + reg)

    def predict_proba(self, theta: Array, X: Array) -> Array:
        return self._forward(theta, X)[-1]

    def loss(self, theta: Array, X: Array, Y: Array) -> float:
        params, *_, p = self._forward(theta, X)
        return self._loss_from(params, p, Y)

    def loss_and_grad(self, theta: Array, X: Array, Y: Array) -> tuple[float, Array]:
        params, acts, d1s, _, _, p = self._forward(theta, X)
        n = X.shape[0]
        delta = (p - Y) / n  # gradient of the *mean* loss: the notebook omitted this 1/n
        grads = [None] * len(params)
        for li in range(len(params) - 1, -1, -1):
            W, _ = params[li]
            gW = acts[li].T @ delta
            if self.l2:
                gW = gW + self.l2 * W
            grads[li] = (gW, delta.sum(axis=0))
            if li > 0:
                delta = (delta @ W.T) * d1s[li - 1]
        return self._loss_from(params, p, Y), self.pack(grads)

    def hvp(self, theta: Array, X: Array, Y: Array, v: Array) -> Array:
        """Exact Hessian-vector product ``H(theta) @ v`` via the R-operator."""
        params, acts, d1s, d2s, zs, p = self._forward(theta, X)
        V = self.unpack(v)
        n = X.shape[0]
        L = len(params)

        # R-forward pass
        Ra = np.zeros_like(X)
        Rzs = []
        for li in range(L):
            W, _ = params[li]
            VW, Vb = V[li]
            Rz = Ra @ W + acts[li] @ VW + Vb
            Rzs.append(Rz)
            if li < L - 1:
                Ra = d1s[li] * Rz
        Rras = [np.zeros_like(X)] + [d1s[i] * Rzs[i] for i in range(L - 1)]

        Rp = p * (Rzs[-1] - np.sum(p * Rzs[-1], axis=1, keepdims=True))

        # backward and R-backward passes together
        delta = (p - Y) / n
        Rdelta = Rp / n
        out = [None] * L
        for li in range(L - 1, -1, -1):
            W, _ = params[li]
            VW, _ = V[li]
            RgW = Rras[li].T @ delta + acts[li].T @ Rdelta
            if self.l2:
                RgW = RgW + self.l2 * VW
            out[li] = (RgW, Rdelta.sum(axis=0))
            if li > 0:
                back = delta @ W.T
                Rdelta = (Rdelta @ W.T + delta @ VW.T) * d1s[li - 1] + back * d2s[li - 1] * Rzs[li - 1]
                delta = back * d1s[li - 1]
        return self.pack(out)

    def accuracy(self, theta: Array, X: Array, Y: Array, chunk: int = 10000) -> float:
        correct = 0
        for i in range(0, X.shape[0], chunk):
            p = self.predict_proba(theta, X[i : i + chunk])
            correct += int(np.sum(p.argmax(1) == Y[i : i + chunk].argmax(1)))
        return correct / X.shape[0]

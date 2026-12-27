"""Datasets: MNIST (downloaded once, checksum-verified) and a synthetic problem for tests."""

from __future__ import annotations

import gzip
import hashlib
import os
import struct
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MNIST_MIRROR = "https://ossci-datasets.s3.amazonaws.com/mnist/"
MNIST_FILES = {
    "train_x": ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
    "train_y": ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
    "test_x": ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
    "test_y": ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"),
}


@dataclass
class Dataset:
    X_train: np.ndarray
    Y_train: np.ndarray
    X_val: np.ndarray
    Y_val: np.ndarray
    X_test: np.ndarray
    Y_test: np.ndarray

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]

    @property
    def n_classes(self) -> int:
        return self.Y_train.shape[1]


def one_hot(labels: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((labels.size, k))
    out[np.arange(labels.size), labels] = 1.0
    return out


def parse_idx(raw: bytes) -> np.ndarray:
    """Parse an (uncompressed) IDX file of unsigned bytes."""
    zero, dtype, ndim = struct.unpack(">HBB", raw[:4])
    if zero != 0 or dtype != 0x08:
        raise ValueError("not a uint8 IDX file")
    shape = struct.unpack(">" + "I" * ndim, raw[4 : 4 + 4 * ndim])
    data = np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim)
    if data.size != int(np.prod(shape)):
        raise ValueError("IDX payload does not match its header")
    return data.reshape(shape)


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _fetch(name: str, md5: str, root: Path) -> np.ndarray:
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    if not path.exists() or _md5(path) != md5:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.part")
        urllib.request.urlretrieve(MNIST_MIRROR + name, tmp)
        if _md5(tmp) != md5:
            tmp.unlink()
            raise OSError(f"checksum mismatch for {name}")
        tmp.replace(path)
    return parse_idx(gzip.decompress(path.read_bytes()))


def load_mnist(root: str | os.PathLike | None = None, n_val: int = 5000) -> Dataset:
    """MNIST scaled to [0, 1] exactly once.

    The notebook divided TensorFlow's already-scaled images by 255 a second time,
    so every input lay in [0, 0.004].

    The last ``n_val`` training images form a validation set; the test set is only
    for final reporting.
    """
    root = Path(root or os.environ.get("QNN_DATA", Path.home() / ".cache" / "qnn"))
    arrs = {k: _fetch(name, md5, root) for k, (name, md5) in MNIST_FILES.items()}
    Xtr = arrs["train_x"].reshape(-1, 784).astype(np.float64) / 255.0
    Xte = arrs["test_x"].reshape(-1, 784).astype(np.float64) / 255.0
    Ytr, Yte = one_hot(arrs["train_y"], 10), one_hot(arrs["test_y"], 10)
    return Dataset(Xtr[:-n_val], Ytr[:-n_val], Xtr[-n_val:], Ytr[-n_val:], Xte, Yte)


def make_synthetic(n: int = 2000, d: int = 20, k: int = 3, seed: int = 0, noise: float = 0.5) -> Dataset:
    """Gaussian blobs: a small, fast, deterministic stand-in for MNIST."""
    rng = np.random.default_rng(seed)
    centers = rng.normal(scale=2.0, size=(k, d))
    labels = rng.integers(k, size=n)
    X = centers[labels] + noise * rng.normal(size=(n, d))
    Y = one_hot(labels, k)
    a, b = int(0.7 * n), int(0.85 * n)
    return Dataset(X[:a], Y[:a], X[a:b], Y[a:b], X[b:], Y[b:])

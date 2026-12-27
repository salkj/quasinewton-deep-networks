"""Config-driven, seeded experiments.

Methodology (vs. the 2018 notebook):

* every (model, optimiser) pair is run for several seeds; for a given seed all
  optimisers start from the **same initial weights** and see the **same sequence of
  mini-batches** (common random numbers), so differences are paired;
* runs stop at an equal **computational budget** (sample-forward-pass units, see
  :mod:`qnn.oracle`) rather than one epoch, and curves are logged against cost and
  wall-clock time as well as iterations;
* train loss is measured on a fixed training subset (not the last mini-batch),
  hyper-parameters are chosen on a validation split, and the test set is touched once
  at the end of each run.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import optimizers
from .data import Dataset, load_mnist, make_synthetic
from .mlp import MLP
from .oracle import Counter, mlp_oracle


@dataclass(frozen=True)
class RunSpec:
    model: dict
    optimizer: dict
    seed: int
    batch_size: int | None
    budget_cost: float
    max_iters: int | None
    eval_every_cost: float
    train_eval_subset: int


def load_dataset(cfg: dict) -> Dataset:
    kind = cfg.get("dataset", "mnist")
    if kind == "mnist":
        return load_mnist(cfg.get("data_dir"))
    if kind == "synthetic":
        return make_synthetic(**cfg.get("synthetic", {}))
    raise ValueError(f"unknown dataset {kind!r}")


def optimizer_label(spec: dict) -> str:
    extras = ",".join(f"{k}={v}" for k, v in sorted(spec.items()) if k not in ("kind", "label"))
    return spec.get("label") or (f"{spec['kind']}({extras})" if extras else spec["kind"])


def model_label(spec: dict) -> str:
    return spec.get("label") or "-".join(map(str, spec["sizes"])) + f"/{spec.get('activation', 'sigmoid')}"


def run_one(spec: RunSpec, data: Dataset) -> dict:
    model = MLP(tuple(spec.model["sizes"]), spec.model.get("activation", "sigmoid"), spec.model.get("l2", 0.0))
    if model.sizes[0] != data.n_features or model.sizes[-1] != data.n_classes:
        raise ValueError(f"model sizes {model.sizes} do not match data ({data.n_features} -> {data.n_classes})")
    ss = np.random.SeedSequence(spec.seed)
    init_ss, batch_ss = ss.spawn(2)
    theta = model.init(np.random.default_rng(init_ss))
    batch_rng = np.random.default_rng(batch_ss)
    opt_kwargs = {k: v for k, v in spec.optimizer.items() if k not in ("kind", "label")}
    opt = optimizers.make(spec.optimizer["kind"], **opt_kwargs)

    n = data.X_train.shape[0]
    sub = np.random.default_rng([spec.seed, 99]).choice(n, size=min(spec.train_eval_subset, n), replace=False)
    Xs, Ys = data.X_train[sub], data.Y_train[sub]

    counter = Counter()
    full = mlp_oracle(model, data.X_train, data.Y_train, counter) if spec.batch_size is None else None

    eval_time = [0.0]  # wall-clock spent measuring, excluded from the "time" axis

    def evaluate(it, t0):
        e0 = time.perf_counter()
        rec = {
            "iter": it,
            "cost": counter.cost,
            "time": e0 - t0 - eval_time[0],
            "train_loss": model.loss(theta, Xs, Ys),
            "val_loss": model.loss(theta, data.X_val, data.Y_val),
            "val_acc": model.accuracy(theta, data.X_val, data.Y_val),
            **{k: v for k, v in counter.snapshot().items() if k != "cost"},
        }
        eval_time[0] += time.perf_counter() - e0
        return rec

    t0 = time.perf_counter()
    curve = [evaluate(0, t0)]
    next_eval = spec.eval_every_cost
    status = "budget"
    it = 0
    max_iters = spec.max_iters if spec.max_iters is not None else 2**62
    for it in range(1, max_iters + 1):
        if spec.batch_size is None:
            oracle = full
        else:
            idx = batch_rng.choice(n, size=spec.batch_size, replace=False)
            oracle = mlp_oracle(model, data.X_train[idx], data.Y_train[idx], counter)
        theta, info = opt.step(theta, oracle)
        if not np.all(np.isfinite(theta)):
            status = "diverged"
            break
        if counter.cost >= next_eval:
            curve.append(evaluate(it, t0))
            while next_eval <= counter.cost:  # one log per step, grid stays aligned
                next_eval += spec.eval_every_cost
        if counter.cost >= spec.budget_cost:
            break
    else:
        status = "max_iters"
    if curve[-1]["iter"] != it:
        curve.append(evaluate(it, t0))

    finite = np.all(np.isfinite(theta))
    return {
        "model": model_label(spec.model),
        "optimizer": optimizer_label(spec.optimizer),
        "seed": spec.seed,
        "batch_size": spec.batch_size,
        "status": status,
        "curve": curve,
        "final": {
            "iters": it,
            "cost": counter.cost,
            "test_loss": model.loss(theta, data.X_test, data.Y_test) if finite else float("nan"),
            "test_acc": model.accuracy(theta, data.X_test, data.Y_test) if finite else float("nan"),
            "val_loss": curve[-1]["val_loss"],
            "val_acc": curve[-1]["val_acc"],
        },
    }


def expand(cfg: dict) -> list[RunSpec]:
    """Cross product of models x optimisers x batch sizes x seeds.

    ``batch_size`` may be ``null`` (full batch), an int, or a list of either; with a
    list the batch size is appended to the optimiser label so runs stay distinguishable.
    """
    b = cfg.get("budget", {})
    bss = cfg.get("batch_size")
    sweep = isinstance(bss, list)
    bss = bss if sweep else [bss]
    return [
        RunSpec(
            model=m,
            optimizer={**o, "label": f"{optimizer_label(o)} bs={bs or 'full'}"} if sweep else o,
            seed=int(s),
            batch_size=bs,
            budget_cost=float(b.get("cost", 1e8)),
            # no iteration cap by default: runs must end on the shared compute budget,
            # otherwise cheap-per-step optimisers stop early and comparisons are unequal
            max_iters=int(b["max_iters"]) if "max_iters" in b else None,
            eval_every_cost=float(cfg.get("eval_every_cost", float(b.get("cost", 1e8)) / 50)),
            train_eval_subset=int(cfg.get("train_eval_subset", 10000)),
        )
        for m in cfg["models"]
        for o in cfg["optimizers"]
        for bs in bss
        for s in cfg.get("seeds", [0])
    ]


_DATA: Dataset | None = None


def _worker_init(cfg):
    global _DATA
    _DATA = load_dataset(cfg)


def _worker_run(spec):
    return run_one(spec, _DATA)


def environment_info() -> dict:
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {
        "git_commit": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


def _pool(workers: int, **kw) -> ProcessPoolExecutor:
    """Process pool whose workers each use one BLAS thread.

    Workers are *spawned* (fresh interpreters) after the thread limits are put in the
    environment; setting them inside an already-forked worker is too late, and N workers
    x M BLAS threads oversubscribes the machine badly.
    """
    import multiprocessing as mp

    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), **kw)


def run_config(cfg: dict, out_dir: str | Path, workers: int = 1) -> Path:
    out = Path(out_dir) / cfg.get("name", "experiment")
    out.mkdir(parents=True, exist_ok=True)
    specs = expand(cfg)
    load_dataset(cfg)  # download/verify once here, before any worker starts
    (out / "meta.json").write_text(json.dumps({"config": cfg, "env": environment_info()}, indent=2))
    path = out / "runs.jsonl"
    with path.open("w") as fh:
        if workers <= 1:
            _worker_init(cfg)
            results = map(_worker_run, specs)
        else:
            ex = _pool(workers, initializer=_worker_init, initargs=(cfg,))
            results = ex.map(_worker_run, specs)
        for i, r in enumerate(results, 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            f = r["final"]
            print(
                f"[{i}/{len(specs)}] {r['model']:<20} {r['optimizer']:<28} seed={r['seed']} "
                f"{r['status']:<9} iters={f['iters']:<6} val_loss={f['val_loss']:.4f} test_acc={f['test_acc']:.4f}",
                flush=True,
            )
        if workers > 1:
            ex.shutdown()
    return path

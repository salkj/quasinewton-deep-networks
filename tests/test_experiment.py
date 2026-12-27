import gzip
import json
import struct

import numpy as np
import pytest

from qnn import data
from qnn.__main__ import main
from qnn.experiment import RunSpec, expand, run_one
from qnn.report import load_runs, mean_ci

CFG = {
    "name": "smoke",
    "dataset": "synthetic",
    "synthetic": {"n": 600, "d": 8, "k": 3},
    "seeds": [0, 1],
    "batch_size": 64,
    "budget": {"cost": 2e5},
    "models": [{"sizes": [8, 6, 3], "activation": "tanh", "l2": 1e-4}],
    "optimizers": [{"kind": "lbfgs", "m": 5}, {"kind": "newton_cg", "max_cg": 5}],
}


def _spec(**kw):
    base = dict(
        model={"sizes": [8, 6, 3]},
        optimizer={"kind": "lbfgs"},
        seed=0,
        batch_size=64,
        budget_cost=1e5,
        max_iters=1000,
        eval_every_cost=2e4,
        train_eval_subset=200,
    )
    base.update(kw)
    return RunSpec(**base)


def test_runs_are_bitwise_reproducible():
    ds = data.make_synthetic(n=600, d=8, k=3)
    a, b = run_one(_spec(), ds), run_one(_spec(), ds)
    strip = lambda r: [{k: v for k, v in c.items() if k != "time"} for c in r["curve"]]  # noqa: E731
    assert strip(a) == strip(b)
    assert a["final"] == b["final"]
    c = run_one(_spec(seed=1), ds)
    assert strip(c) != strip(a)


def test_optimizers_share_initialisation_for_a_seed():
    ds = data.make_synthetic(n=600, d=8, k=3)
    a = run_one(_spec(optimizer={"kind": "gd"}), ds)
    b = run_one(_spec(optimizer={"kind": "lbfgs"}), ds)
    assert a["curve"][0]["val_loss"] == b["curve"][0]["val_loss"]


def test_budget_is_respected_and_loss_falls():
    ds = data.make_synthetic(n=600, d=8, k=3)
    r = run_one(_spec(), ds)
    assert r["status"] == "budget"
    # may overshoot by at most one iteration's worth of work
    assert r["final"]["cost"] < 1e5 * 1.5
    assert r["curve"][-1]["val_loss"] < r["curve"][0]["val_loss"]


def test_shape_mismatch_is_an_error():
    with pytest.raises(ValueError):
        run_one(_spec(model={"sizes": [5, 3]}), data.make_synthetic(n=100, d=8, k=3))


def test_expand_crosses_models_optimizers_seeds():
    assert len(expand(CFG)) == 1 * 2 * 2
    specs = expand({**CFG, "batch_size": [32, None]})
    assert len(specs) == 8
    assert {s.batch_size for s in specs} == {32, None}
    assert any(s.optimizer["label"].endswith("bs=full") for s in specs)


def test_cli_end_to_end(tmp_path):
    import yaml

    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump(CFG))
    assert main(["run", str(cfg), "--out", str(tmp_path)]) == 0
    runs = load_runs(tmp_path / "smoke" / "runs.jsonl")
    assert len(runs) == 4
    assert (tmp_path / "smoke" / "report.md").read_text().count("|") > 10
    meta = json.loads((tmp_path / "smoke" / "meta.json").read_text())
    assert meta["config"]["name"] == "smoke"


def test_parse_idx_and_scaling():
    imgs = np.array([[[0, 255], [128, 1]]], dtype=np.uint8)
    raw = struct.pack(">HBB", 0, 8, 3) + struct.pack(">III", 1, 2, 2) + imgs.tobytes()
    np.testing.assert_array_equal(data.parse_idx(gzip.decompress(gzip.compress(raw))), imgs)
    with pytest.raises(ValueError):
        data.parse_idx(raw[:-1])


def test_mean_ci():
    m, h = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and h == pytest.approx(2.4842, rel=1e-3)
    assert mean_ci([5.0]) == (5.0, 0.0)


def test_report_excludes_diverged_and_capped_runs():
    from qnn.report import summarise

    def run(status, acc):
        return {
            "model": "m",
            "optimizer": "o",
            "status": status,
            "final": {"val_loss": 1.0, "test_acc": acc, "iters": 1},
        }

    table = summarise([run("budget", 0.9), run("budget", 0.9), run("diverged", float("nan")), run("max_iters", 0.1)])
    row = table.splitlines()[-1]
    assert "| 4 | 2 | 1 | 1 |" in row and "0.9000 ± 0.0000" in row


def test_no_iteration_cap_by_default():
    assert expand(CFG)[0].max_iters is None
    assert expand({**CFG, "budget": {"cost": 1, "max_iters": 7}})[0].max_iters == 7

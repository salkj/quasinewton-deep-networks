"""Aggregate ``runs.jsonl`` over seeds: a summary table with 95% CIs and cost curves."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def load_runs(path: str | Path) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def mean_ci(x, level: float = 0.95) -> tuple[float, float]:
    """Mean and half-width of a t-interval (0 half-width for a single run)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan"), float("nan")
    if x.size == 1:
        return float(x[0]), 0.0
    h = stats.t.ppf(0.5 + level / 2, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return float(x.mean()), float(h)


def summarise(runs: list[dict]) -> str:
    groups = defaultdict(list)
    for r in runs:
        groups[(r["model"], r["optimizer"])].append(r)
    lines = [
        "Means are over runs that reached the budget (n); diverged runs and runs that hit",
        "the iteration cap are counted separately and **excluded**, so check those columns.",
        "",
        "| model | optimiser | seeds | n | diverged | iter cap | val loss | test acc | iters |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (m, o), rs in sorted(groups.items()):
        ok = [r for r in rs if r["status"] == "budget"]
        vl = mean_ci([r["final"]["val_loss"] for r in ok])
        ta = mean_ci([r["final"]["test_acc"] for r in ok])
        it = np.mean([r["final"]["iters"] for r in ok]) if ok else float("nan")
        div = sum(r["status"] == "diverged" for r in rs)
        cap = sum(r["status"] == "max_iters" for r in rs)
        lines.append(
            f"| {m} | {o} | {len(rs)} | {len(ok)} | {div} | {cap} | {vl[0]:.4f} ± {vl[1]:.4f} "
            f"| {ta[0]:.4f} ± {ta[1]:.4f} | {it:.0f} |"
        )
    return "\n".join(lines)


def plot_curves(runs: list[dict], out: Path, metric: str = "val_loss", x: str = "cost") -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_model = defaultdict(lambda: defaultdict(list))
    for r in runs:
        by_model[r["model"]][r["optimizer"]].append(r)
    paths = []
    for model, opts in by_model.items():
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for opt, rs in sorted(opts.items()):
            rs = [r for r in rs if r["status"] == "budget"]  # diverged/capped runs would truncate the axis
            if not rs:
                continue
            xmax = min(r["curve"][-1][x] for r in rs)
            grid = np.linspace(0, xmax, 100)
            ys = np.array([np.interp(grid, [c[x] for c in r["curve"]], [c[metric] for c in r["curve"]]) for r in rs])
            mu = ys.mean(0)
            ax.plot(grid, mu, label=f"{opt} (n={len(rs)} reached budget)")
            if len(rs) > 1:
                se = ys.std(0, ddof=1) / np.sqrt(len(rs))
                ax.fill_between(grid, mu - 1.96 * se, mu + 1.96 * se, alpha=0.2)
        ax.set_xlabel({"cost": "cost (sample forward-pass equivalents)", "time": "seconds"}.get(x, x))
        ax.set_ylabel(metric)
        if metric.endswith("loss"):
            ax.set_yscale("log")
        ax.set_title(model)
        ax.legend(fontsize=7)
        fig.tight_layout()
        p = out / f"{model.replace('/', '_')}_{metric}_vs_{x}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    runs = load_runs(run_dir / "runs.jsonl")
    table = summarise(runs)
    figs = plot_curves(runs, run_dir) + plot_curves(runs, run_dir, x="time")
    md = run_dir / "report.md"
    md.write_text(
        f"# {run_dir.name}\n\nMean ± 95% CI over seeds.\n\n{table}\n\n"
        + "\n".join(f"![{p.stem}]({p.name})" for p in figs)
        + "\n"
    )
    return md

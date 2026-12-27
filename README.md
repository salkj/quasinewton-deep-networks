# Quasi-Newton and Newton-type methods for neural networks

NumPy implementations of gradient descent, L-BFGS, line-search Newton-CG and
Steihaug trust-region Newton-CG for training small fully connected softmax classifiers
on MNIST, with a seeded, config-driven experiment runner.

This began as the 2018 UCL Numerical Optimisation coursework
([report](Salkey_Jayson_17045589_optimising-neural-networks.pdf)). The original notebook
is in the git history at `063e8ba`. This version replaces it with a tested package and
fixes several bugs that affected the reported results (listed below).

## Quick start

```bash
pip install -e ".[dev]"
pytest                                          # 59 tests, < 1 min
python -m qnn run configs/smoke.yaml            # synthetic data, seconds
python -m qnn run configs/mnist_quick.yaml --workers 8   # MNIST, ~20 min on 8 cores
```

Each run writes `results/<name>/` containing:

* `runs.jsonl`: one line per (model, optimiser, seed), holding the full learning curve
  against iterations, compute cost and wall-clock time, plus final test metrics;
* `meta.json`: the exact config, git commit, dirty flag and library versions;
* `report.md` and `*.png`: mean ± 95% CI over seeds, with loss-vs-cost and
  loss-vs-time curves.

`python -m qnn report results/<name>` rebuilds the report from `runs.jsonl`.

MNIST is downloaded once to `~/.cache/qnn` (override with `QNN_DATA`) and is
checksum-verified.

## Layout

| module | contents |
|---|---|
| `qnn/mlp.py` | MLP with flat parameters; mean cross-entropy + L2; exact gradient; **exact Hessian-vector product** via Pearlmutter's R-operator |
| `qnn/oracle.py` | objective oracles that count loss / gradient / Hv evaluations and accumulate cost |
| `qnn/linesearch.py` | Armijo backtracking; strong-Wolfe search (N&W Alg. 3.5/3.6) |
| `qnn/optimizers.py` | GD, Adam, L-BFGS (two-loop), Newton-CG, Steihaug-TR, truncated CG |
| `qnn/experiment.py` | config expansion, seeding, budgets, evaluation protocol, parallel runs |
| `qnn/report.py` | aggregation over seeds, CIs, plots |
| `configs/` | `smoke`, `mnist_quick`, and the three studies from the report: `depth_sweep`, `batch_size_sweep`, `width_sweep` |

## Bugs fixed from the 2018 notebook

These change the numbers in the report, so its conclusions should be re-checked
against the new runs.

1. **Inputs divided by 255 twice.** `input_data.read_data_sets` already returns
   images in [0, 1], and the notebook divided by 255 again, so every pixel lay in
   [0, 0.004].
2. **Gradient off by a factor of the batch size.** The loss was the batch *mean*,
   but back-propagation used `(p - y)` without `1/n`. Armijo conditions and the
   trust-region model therefore compared a mean loss against a summed gradient, and
   the inconsistency grew with batch size, which confounds the batch-size study.
3. **CG corrupted its own Hessian-vector products.** `r = cGrad` aliased the gradient
   array and `r += a*Bd` then modified it in place. Every finite-difference
   `Bd = (∇f(w + h d) − cGrad)/h` after the first CG iteration used the wrong
   `cGrad`. This affected both Newton-CG and Steihaug.
4. **L-BFGS stored one pair too few and skipped the curvature check.** History was
   trimmed at `len >= M`, keeping M−1 pairs, and pairs were accepted when
   `sum(y) != 0` rather than when `sᵀy > 0`, which is what keeps the approximation
   positive definite. The notebook also built a dense `n × n` identity for `H₀`
   (2 GB for one 784×20 layer); the new version scales by γ.
5. **Each weight matrix was optimised separately, using out-of-date gradients.**

   *Before:* each training step ran one forward and one backward pass, which gave an
   error signal (delta) for every layer. The code then looped over the weight matrices
   from the input layer to the output layer. For each matrix `W_l` it:
   1. formed that matrix's gradient from the stored deltas;
   2. computed a search direction for `W_l` alone (L-BFGS kept a separate history per
      matrix, and Newton-CG used only that matrix's own block of the Hessian);
   3. line-searched along that direction with every other matrix held fixed;
   4. updated `W_l`.

   The deltas were never recomputed inside the loop. By the time `W_2` was updated,
   `W_1` had already moved, but `W_2`'s gradient still came from the old `W_1`.
   Curvature between layers (how changing `W_1` alters the best `W_2`) was ignored
   entirely.

   This looks like block coordinate descent (BCD), since one block is updated at a
   time with the others fixed, but it is not standard BCD. Standard (Gauss–Seidel)
   BCD recomputes each block's gradient at the current point, after the earlier
   blocks have moved. The notebook mixed two points:
   * every block's **search direction** came from the gradient at the start of the
     sweep;
   * every block's **line search** evaluated the loss at the current, partly updated
     point.

   So the Armijo test compared `f(current + αp) ≤ f(current) + c₁ α g_oldᵀp`, with
   `p` not guaranteed to be a descent direction at the current point, and the
   backtracking loop had no iteration cap. L-BFGS curvature pairs were formed as
   `y = ∇f(new point) − g_old`, so `y` didn't measure that block's curvature. None of
   the convergence guarantees of BCD, L-BFGS or Newton-CG apply to this hybrid, and
   it is not the algorithm the report describes and analyses.

   The stale gradients alone were harmless. With a fixed step size, updating `W_1`
   from the start-of-sweep gradient, then `W_2` from that same gradient, and so on,
   gives exactly the same result as updating every layer at once, which is how MLPs
   are normally trained (backprop goes layer by layer only to compute gradients, not
   to apply updates). The notebook drifted from that because each layer ran its own
   line search, and its L-BFGS curvature pairs were measured at points where some
   layers had already moved.

   *Now:* all weights and biases form one parameter vector `θ`. Each iteration:
   1. computes the gradient of the loss with respect to all of `θ` at the current
      point, in one backward pass;
   2. computes one search direction over all of `θ`: L-BFGS keeps a single history of
      whole-network `(s, y)` pairs, and Newton-CG / Steihaug use Hessian-vector
      products of the full Hessian, including cross-layer terms;
   3. runs one line search, or one trust-region test, along that direction;
   4. updates every layer at once.

   Every gradient is therefore exact for the point where it's used, and the
   optimisers are the textbook methods.

6. **Weights initialised N(0, 1)** saturated the sigmoid units at once with 784
   inputs. Glorot initialisation is now used, and biases are added (the notebook's
   bias code was commented out).
7. **Train accuracy measured on the last mini-batch only,** with one unseeded run
   per configuration.

## Methodology changes

* **Equal compute, not equal epochs.** One Newton-CG iteration can cost as much as 20+
  gradient steps, so comparing per iteration or per epoch flatters second-order
  methods. Every evaluation is counted (loss = 1, gradient = 3, Hv = 6
  forward-pass-equivalents per sample), runs stop at the same budget with no iteration
  cap, and curves are plotted against cost and wall-clock time (time spent on
  measurement is excluded). The report counts diverged runs separately and leaves them
  out of means rather than silently averaging over the survivors.
* **Exact second-order information.** Hv products come from the R-operator, not
  finite differences, so the comparison measures the algorithms rather than FD noise.
  The tests check Hv against a finite-difference Hessian for every activation.
* **Seeds and paired comparisons.** Every configuration runs over several seeds. For a
  given seed, all optimisers share the same initial weights and the same mini-batch
  sequence (common random numbers). Reports give mean ± 95% t-intervals.
* **Train/validation/test split.** 55k/5k/10k. Hyper-parameters should be chosen on
  validation; the test set is read once at the end of each run. Train loss is measured
  on a fixed 10k subset.
* **Consistent stochastic curvature.** L-BFGS forms `y` from two gradients on the
  *same* mini-batch, so `y` reflects curvature rather than sampling noise.
* **A tuned first-order baseline (Adam).** Without one, "second-order beats SGD"
  says little.

## Result: MNIST check (`configs/mnist_quick.yaml`)

784-20-10 sigmoid network, L2 = 1e-4, batch 1000, equal budget of 3·10⁷ cost units
(about 180 epochs' worth of gradient evaluations), 3 seeds. Every run ended on the
budget (none diverged or hit an iteration cap). Mean ± 95% CI:

| optimiser | val loss | test acc | iterations |
|---|---|---|---|
| Adam (lr 3e-3) | 0.179 ± 0.010 | **96.23 ± 0.02 %** | 10000 |
| L-BFGS (m = 10, Wolfe) | 0.186 ± 0.009 | 95.80 ± 0.40 % | 5000 |
| GD (Armijo) | 0.186 ± 0.019 | 95.76 ± 0.40 % | 7500 |
| Steihaug-TR (≤20 CG) | 0.236 ± 0.015 | 94.21 ± 0.96 % | 1348 |
| Newton-CG (≤20 CG) | 0.366 ± 0.156 | 90.19 ± 5.86 % | 968 |

At equal compute and this batch size, the Newton-type methods fall behind: each
iteration spends most of the budget on Hv products estimated from a 1000-sample batch.
L-BFGS roughly matches gradient descent. This is a 3-seed, single-architecture check,
not the full study. The sweeps in `configs/` reproduce the report's three experiments
under the corrected protocol (5 seeds each, the same 3·10⁷ budget, no iteration cap;
expect several CPU-hours each, mostly in the batch-size-1 runs):

```bash
python -m qnn run configs/depth_sweep.yaml --workers 16
python -m qnn run configs/batch_size_sweep.yaml --workers 16
python -m qnn run configs/width_sweep.yaml --workers 16
```

## Tests

`pytest` covers:

* gradients and Hv products against finite differences, for sigmoid, tanh and relu,
  with and without L2;
* symmetry and linearity of Hv;
* regression tests for bugs 2–4;
* the L-BFGS two-loop recursion against the explicit BFGS inverse-update formula;
* strong-Wolfe and Armijo conditions;
* CG solving SPD systems, and Steihaug staying in the trust region and hitting the
  boundary on negative curvature;
* convergence of every second-order method to the Rosenbrock minimum (checked against
  SciPy);
* one-step Newton convergence on a quadratic;
* bit-for-bit reproducibility of runs, shared initialisation across optimisers, budget
  accounting, the IDX parser, and the CLI end to end.

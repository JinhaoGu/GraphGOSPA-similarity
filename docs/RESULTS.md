# Results and implementation details

Measured on Colab with the benchmark script `scripts/run_regression.py`. Usage is in the [README](../README.md).

## Cost of the distance matrix

Measured on Colab with $c=3$, $p=2$, for one value of $\epsilon$ (HiGHS on a
high-RAM CPU VM with 8 vCPU; PDHG on an NVIDIA L4, `tol=1e-3`):

| Dataset | Molecules | Mean / max atoms | Pairs | HiGHS, 8 vCPU | PDHG, L4 |
|---|---:|---:|---:|---:|---:|
| Photoswitch | 392 | – | 0.08 M | 14 min | – |
| FreeSolv | 642 | 8.7 / 24 | 0.21 M | 9 min | 4.1 min |
| ESOL | 1128 | 13.3 / 55 | 0.64 M | 32–80 min (varies by VM) | 16 min |
| Lipophilicity | 4200 | 27.0 / 115 | 8.8 M | about 2–3 days (estimate) | 5.4 h |

The PDHG error does not change the GP. With `tol=1e-3` the largest relative
error of a distance is $5 \times 10^{-4}$ on FreeSolv and ESOL, and the test
RMSE on the 20 splits differs from the exact matrix by at most 0.0017
(FreeSolv: 1.3400 vs 1.3402) and 0.0006 (ESOL: 0.6494 vs 0.6492). The small
errors raise the negative-type violation from about $10^{-17}$ to $10^{-8}$ to
$10^{-7}$, so the benchmark script accepts violations up to $10^{-6}$ for this
solver. A smaller `tol` gave no better GP and was 2 to 2.5 times slower.

The distance only depends on $(c, p, \epsilon)$, so each matrix is computed once
per parameter setting.

## Benchmark

Benchmark script with $c=3$, $p=2$, $p'=1$, 20 random 80/20 splits, mean ±
standard error. In each split, $\epsilon$ is chosen by the training log
marginal likelihood among the values of negative type in the sweep below
(ESOL 0.6, 1.0; FreeSolv 0.2–1.2; Photoswitch 0.2–4.0). NLPD is on
standardised targets.

| Dataset | RMSE | MAE | $R^2$ | NLPD | Chosen $\epsilon$ (splits) |
|---|---:|---:|---:|---:|---|
| ESOL | 0.651 ± 0.010 | 0.489 ± 0.006 | 0.902 ± 0.003 | 0.232 ± 0.036 | 1.0 (19), 0.6 (1) |
| FreeSolv | 1.340 ± 0.067 | 0.885 ± 0.021 | 0.878 ± 0.011 | 0.269 ± 0.038 | 1.2 (20) |
| Photoswitch | 21.89 ± 0.77 | 14.30 ± 0.34 | 0.886 ± 0.007 | 0.285 ± 0.023 | 3.2 (15), 2.8 (3), 2.4 (1), 3.6 (1) |
| Lipophilicity* | 0.720 ± 0.006 | 0.534 ± 0.004 | 0.638 ± 0.005 | 0.856 ± 0.010 | 1.0 (20) |

\* Lipophilicity: $\epsilon \in \{0.6, 1.0\}$, distances from the PDHG solver
(`--solver pdhg`, `tol=1e-3`), PyTorch backend
([`results`](results)). $\epsilon = 1.0$ has the higher likelihood
and the lower test RMSE on every split ($\epsilon = 0.6$ alone: RMSE
0.741 ± 0.006, NLPD 0.887 ± 0.010). Neither matrix is quite of negative type
(violation $1.6 \times 10^{-6}$ at 0.6, $5.8 \times 10^{-6}$ at 1.0), so the
runs used `--allow-indefinite`; all 40 fits were positive definite (at 1.0
no predictive variance was clipped). At $\epsilon = 1.0$ the violation comes
from one eigenvalue of $-J D J/2$ ($-0.080$, against a largest of 1983).
Replacing the 20 rows that carry most of its eigenvector by exact HiGHS
values (PDHG error on them at most $5 \times 10^{-4}$) leaves it unchanged,
so the exact distance is most likely also slightly short of negative type at
this $\epsilon$ on all 4200 molecules. Random subsets of 300 to 500 molecules
are of negative type.

The PyTorch, GPyTorch and GPflow backends give the same numbers on every split.
For comparison, [1] reports RMSE 0.66 ± 0.01 (ESOL), 1.37 ± 0.05 (FreeSolv),
0.70 ± 0.03 (Lipophilicity) and 21.44 ± 0.68 (Photoswitch), with Adam
(learning rate 0.001, 2000 iterations) instead of L-BFGS.

## Effect of $\epsilon$

![RMSE and NLPD against epsilon](epsilon_sweep.png)

Each point is one fixed $\epsilon$ (20 splits, GPyTorch backend; gray band:
the distance matrix is not of negative type). Data:
[`epsilon_sweep/`](epsilon_sweep); figure: `scripts/plot_epsilon_sweep.py`.

- **FreeSolv**: RMSE and NLPD are lowest at $\epsilon = 1.2$, the largest value
  of negative type. Above it, RMSE rises slowly and NLPD becomes erratic
  (1.9 at $\epsilon = 1.6$ and 2.8): some predictive variances fall below the
  noise variance.
- **Photoswitch**: the distance is of negative type up to $\epsilon = 4.0$. RMSE
  falls from 32.3 ($\epsilon = 0.2$) to 21.5 ($\epsilon = 2.0$), is flat up to
  3.6 and rises at 4.0 (22.2); NLPD is lowest at 3.2 (0.281).
- **ESOL**: 0.660, 0.649 and 0.659 at $\epsilon$ = 0.6, 1.0, 1.4; 1.4 is not of
  negative type.
- Where the similarity is indefinite, the optimum depends on the optimiser. At
  FreeSolv $\epsilon = 2.6$, one split of the PyTorch backend (torch L-BFGS)
  ended at a degenerate point (mean RMSE 7.5), while SciPy L-BFGS-B gave 1.54.
  Where it is of negative type, all backends agree to $10^{-4}$ in RMSE.

| $\epsilon$ | ESOL RMSE | FreeSolv RMSE | FreeSolv NLPD | Photoswitch RMSE | Photoswitch NLPD |
|---:|---:|---:|---:|---:|---:|
| 0.2 | | 1.718 | 0.444 | 32.28 | 0.696 |
| 0.6 | 0.660 | 1.473 | 0.322 | 26.39 | 0.468 |
| 1.0 | 0.649 | 1.352 | 0.270 | 23.90 | 0.382 |
| 1.2 | | **1.340** | **0.269** | 23.22 | 0.358 |
| 1.4 | 0.659* | 1.382* | 0.322* | 22.59 | 0.335 |
| 1.6 | | 1.429* | 1.874* | 22.15 | 0.318 |
| 2.0 | | 1.494* | 0.574* | **21.54** | 0.294 |
| 2.4 | | 1.555* | 0.921* | 21.67 | 0.289 |
| 2.8 | | 1.556* | 1.912* | 21.76 | 0.286 |
| 3.2 | | | | 21.76 | **0.281** |
| 3.6 | | | | 21.83 | 0.283 |
| 4.0 | | | | 22.22 | 0.298 |

\* not of negative type. Full table with standard errors: `python scripts/plot_epsilon_sweep.py docs/epsilon_sweep out.png`.

## Effect of the power $p'$

$\exp(-d^{p'}/\ell)$ with $p' < 1$ is positive semidefinite for a wider range
of $\epsilon$, because $d^{p'}$ is of negative type more often than $d$. With
$p' = 0.75$ (`--power 0.75`, same distance matrices, PyTorch backend,
[`power_0.75`](power_0.75)):

| | $p' = 1$ | $p' = 0.75$ |
|---|---|---|
| FreeSolv, $\epsilon$ of negative type | 0.2–1.2 | all tested, 0.2–3.0 |
| FreeSolv, best RMSE | 1.340 ($\epsilon$ = 1.2), NLPD 0.269 | 1.323 ($\epsilon$ = 1.6), NLPD 0.324 |
| ESOL, $\epsilon$ of negative type | 0.6, 1.0 | 0.6, 1.0, 1.4 |
| ESOL, best RMSE | 0.649 ($\epsilon$ = 1.0), NLPD 0.231 | 0.656 ($\epsilon$ = 1.0), NLPD 0.266 |
| Lipophilicity, violation at $\epsilon$ = 1.0 | $5.8 \times 10^{-6}$ | $7 \times 10^{-7}$ |
| Lipophilicity, RMSE at $\epsilon$ = 1.0 | 0.720, NLPD 0.856 | 0.718, NLPD 0.865 |

At the same $\epsilon$, $p' = 0.75$ is worse for small $\epsilon$ and better
for the $\epsilon$ where $p' = 1$ is not of negative type. Its best RMSE is
about the same as that of $p' = 1$, and its NLPD is worse. When the
likelihood chooses among both powers and all negative-type $\epsilon$, it
picks $p' = 1$ on every split of FreeSolv and ESOL. So $p' = 1$ stays the
default; $p' < 1$ is a way to keep the kernel positive semidefinite when a
large $\epsilon$ is wanted.

## Negative type on these datasets

With $c=3$, $p=2$, $p'=1$ the distance is of negative type for $\epsilon \le 1.2$ on FreeSolv, $\epsilon \le 1.0$ on ESOL, and every tested $\epsilon \le 4.0$ on Photoswitch. A smaller power helps: on FreeSolv, $d^{0.75}$ is of negative type at $\epsilon$ = 1.6, 2.0 and 2.8, where $d$ is not.


## Implementation details

In the code, an atom's attribute is its one-hot atom type scaled by
$c/\sqrt{2}$, so two different atom types are at distance exactly $c$.
Hydrogens are implicit. Aromatic bonds are kekulised, so edge weights are bond
orders 1, 2 and 3. `graphgospa_gp/graph_gospa_lp.py` is a copy of the LP in
[The-graph-GOSPA-metric](https://github.com/JinhaoGu/The-graph-GOSPA-metric).

All backends fit $\lambda$, $\ell$, a constant mean and the
  noise variance (lower bound $10^{-4}$ on standardised targets) with the same
  softplus parametrisation and the same start: the lengthscale at the median
  of $d^{p'}$ over the training pairs, $\lambda$ and the noise variance at 1.
  GPyTorch and GPflow use SciPy's L-BFGS-B; the PyTorch backend uses
  `torch.optim.LBFGS`. Hyperparameters whose covariance matrix is not positive
  definite get a large loss, so the line search steps back from them.
  `optimizer="adam"` uses Adam instead.

[1] J. Gu, Á. F. García-Fernández, R. E. Firth, "Graph GOSPA similarity function for Gaussian process regression on graphs," EUSIPCO 2025, pp. 2387–2391.

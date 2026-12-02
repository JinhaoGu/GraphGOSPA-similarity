# Graph GOSPA similarity for Gaussian process regression

Gaussian process (GP) regression on molecular graphs with a similarity function
built from the graph GOSPA metric [1, 2]:

$$k(X, Y) = \lambda \exp\left(-\frac{d_p^{(c,\epsilon)}(X, Y)^{p'}}{\ell}\right)$$

where $d_p^{(c,\epsilon)}$ is the LP graph GOSPA distance between the molecular
graphs $X$ and $Y$. It penalises atoms of different types (cost $c$), unmatched
atoms ($c^p/2$ each) and bond mismatches ($\epsilon^p$ times the bond order
difference). The repository has two implementations of the same model:
**GPyTorch** and **GPflow**.

## Install

```bash
git clone https://github.com/JinhaoGu/GraphGOSPA-similarity
cd GraphGOSPA-similarity
pip install -e ".[gpytorch]"     # or ".[gpflow]", or ".[gpytorch,gpflow,test]"
```

## Usage

The GP never solves an LP during training. You compute the distance matrix of
all molecules (training and test) once, and the GP inputs are row indices into
that matrix.

```python
import numpy as np
from graphgospa_gp import load_dataset, molecules_to_graphs, pairwise_distances
from graphgospa_gp.gpytorch_gp import GraphGOSPAGP     # or graphgospa_gp.gpflow_gp

smiles, y = load_dataset("FreeSolv")                   # or your own SMILES and targets
graphs = molecules_to_graphs(smiles, c=3.0)            # atom type -> node attribute
D = pairwise_distances(graphs, c=3.0, p=2.0, epsilon=1.0, n_jobs=-1)

idx = np.random.default_rng(0).permutation(len(y))
train, test = idx[:500], idx[500:]
gp = GraphGOSPAGP(D, power=1.0).fit(train, y[train])   # fits lambda, ell, noise, mean
mean, var = gp.predict(test)                           # predictive mean and variance of y
```

`GraphGOSPAGP` has the same interface in both backends: `fit`, `predict`,
`nlpd`, `log_marginal_likelihood` and `hyperparameters`. The kernels
themselves (`GraphGOSPAKernel`) can be used in your own GPyTorch or GPflow
models.

To predict new molecules, compute the distances between the new and the training
molecules with `pairwise_distances(new_graphs, train_graphs, ...)`, or compute
one matrix over all molecules together.

### Benchmark script

```bash
python scripts/run_regression.py --dataset FreeSolv --backend gpytorch \
    --epsilon 0.4 0.8 1.2 1.6 2.0 2.4 2.8 --n-splits 20
```

It uses 20 random 80/20 splits. For each split it fits one GP per value of
$\epsilon$ and keeps the one with the highest training log marginal likelihood.
Distance matrices are cached in `cache/`, so later runs (for example with the
other backend) skip the LPs. Datasets: `ESOL`, `FreeSolv`, `Lipophilicity`,
`Photoswitch` (in `graphgospa_gp/data/`).

## Cost of the distance matrix

Each pair of molecules is one small LP solved with HiGHS (SciPy). Measured on
a Colab high-RAM CPU VM (8 vCPU), with $c=3$, $p=2$, for one value of $\epsilon$:

| Dataset | Molecules | Mean / max atoms | Time per pair (1 core) | Pairs | Whole matrix |
|---|---:|---:|---:|---:|---:|
| FreeSolv | 642 | 8.7 / 24 | 12 ms | 0.21 M | 9 min |
| ESOL | 1128 | 13.3 / 55 | 28 ms | 0.64 M | 80 min |
| Lipophilicity | 4200 | 27.0 / 115 | 93 ms | 8.8 M | about 2–3 days (estimate) |

The distance only depends on $(c, p, \epsilon)$, so each matrix is computed once
per parameter setting. For larger graphs the GPU solver in
[The-graph-GOSPA-metric](https://github.com/JinhaoGu/The-graph-GOSPA-metric)
computes the same LP.

## Results

Benchmark script with $c=3$, $p=2$, $p'=1$, 20 random 80/20 splits, mean ±
standard error. Candidate values of $\epsilon$: 0.4, 0.8, 1.2 for FreeSolv and
Photoswitch (larger values were not of negative type on FreeSolv and were
skipped), 1.0 for ESOL. NLPD is on standardised targets.

| Dataset | RMSE | MAE | $R^2$ | NLPD | Chosen $\epsilon$ |
|---|---:|---:|---:|---:|---:|
| ESOL | 0.649 ± 0.010 | 0.488 ± 0.006 | 0.903 ± 0.003 | 0.231 ± 0.035 | 1.0 |
| FreeSolv | 1.340 ± 0.067 | 0.885 ± 0.021 | 0.878 ± 0.011 | 0.269 ± 0.038 | 1.2 in 20/20 splits |
| Photoswitch | 23.22 ± 0.41 | 15.65 ± 0.28 | 0.873 ± 0.005 | 0.358 ± 0.021 | 1.2 in 20/20 splits |

The GPyTorch and GPflow implementations give the same numbers on every split.
For comparison, [1] reports RMSE 0.66 ± 0.01 (ESOL), 1.37 ± 0.05 (FreeSolv)
and 21.44 ± 0.68 (Photoswitch) with the original GPflow code, which chose
$\epsilon$ by a grid search over [0, 3] and trained with Adam.

## Notes

- **Positive semidefiniteness.** $\exp(-d^{p'}/\ell)$ is positive
  semidefinite for every $\ell$ when $d^{p'}$ is of negative type
  (Schoenberg). Graph GOSPA is not of negative type in general, but it can be
  on a given dataset: on FreeSolv with $c=3$, $p=2$, $p'=1$ it is for
  $\epsilon \le 1.2$ and it is not for $\epsilon \ge 1.6$.
  `negative_type_violation(D)` checks a distance matrix. The benchmark script
  skips values of $\epsilon$ that fail the check (`--allow-indefinite` keeps
  them). If a fit's covariance matrix is not positive definite,
  `fit` raises `NotPositiveDefiniteError`. Predictive variances below the noise
  variance are raised to it, with a warning.
- **Node attributes.** An atom's attribute is its one-hot atom type scaled by
  $c/\sqrt{2}$. Two different atom types are then at distance exactly $c$,
  which gives the discrete base metric used in [1]. Hydrogens are implicit.
  Aromatic bonds are kekulised, so edge weights are bond orders 1, 2 and 3.
- **LP relaxation.** The distance is the LP relaxation of graph GOSPA [2].
  `graphgospa_gp/graph_gospa_lp.py` is a copy of the
  implementation in
  [The-graph-GOSPA-metric](https://github.com/JinhaoGu/The-graph-GOSPA-metric).
- **Fitting.** Both backends fit $\lambda$, $\ell$, a constant mean and the
  noise variance (lower bound $10^{-4}$ on standardised targets) with SciPy's
  L-BFGS-B, so they give the same result. The lengthscale starts at the median
  of $d^{p'}$ over the training pairs, $\lambda$ and the noise variance at 1.
  `optimizer="adam"` uses Adam instead.

## Citation

```bibtex
@inproceedings{gu2025gpgraphgospa,
  author    = {Gu, Jinhao and Garc{\'\i}a-Fern{\'a}ndez, {\'A}ngel F. and Firth, Robert E.},
  title     = {Graph {GOSPA} similarity function for {Gaussian} process regression on graphs},
  booktitle = {2025 33rd European Signal Processing Conference (EUSIPCO)},
  pages     = {2387--2391},
  year      = {2025}
}
```

[1] J. Gu, Á. F. García-Fernández, R. E. Firth, "Graph GOSPA similarity function for Gaussian process regression on graphs," EUSIPCO 2025, pp. 2387–2391.

[2] J. Gu, Á. F. García-Fernández, R. E. Firth, L. Svensson, "Graph GOSPA metric: a metric to measure the discrepancy between graphs of different sizes," IEEE Transactions on Signal Processing, 2024. [arXiv:2311.07596](https://arxiv.org/abs/2311.07596)

## Data

The CSV files are the versions distributed with
[FlowMO](https://github.com/Ryan-Rhys/FlowMO) and
[GAUCHE](https://github.com/leojklarner/gauche). Original sources: ESOL
(Delaney, 2004), FreeSolv (Mobley and Guthrie, 2014), Lipophilicity (ChEMBL,
via MoleculeNet; Wu et al., 2018) and the Photoswitch dataset (Griffiths et
al., 2022). Please cite the original sources when you use them.

## Licence

MIT

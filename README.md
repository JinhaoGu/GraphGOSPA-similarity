# Graph GOSPA similarity for Gaussian process regression

Code for the EUSIPCO 2025 paper *Graph GOSPA similarity function for Gaussian
process regression on graphs* [1]: Gaussian process (GP) regression on
molecular graphs with a similarity function built from the graph GOSPA
metric [2]. The repository has three implementations of the same model:
**plain PyTorch**, **GPyTorch** and **GPflow**. They give the same results.

## The paper

GPs suit small datasets and quantify uncertainty, but they need a kernel for
their inputs. For graphs there are three usual choices: diffusion kernels on a
graph metric such as the graph edit distance (GED), which are expensive;
transformations of the GED, which is NP-hard to compute; and kernels on
features extracted from the graphs (random walk, Weisfeiler-Lehman), which can
lose information.

The paper proposes a similarity function based on the graph GOSPA metric [2],
a metric for graphs of different sizes. Graph GOSPA finds an optimal
assignment between the nodes of two graphs and penalises node attribute errors
for assigned nodes, the number of unassigned nodes and the number of edge
mismatches. Its LP relaxation is also a metric and is computed in polynomial
time. The similarity function is

$$k(X, Y) = \lambda \exp\left(-\frac{d_p^{(c,\epsilon)}(X, Y)^{p'}}{\ell}\right)$$

For $p' = p$ it splits into a product of similarities for node attributes,
unassigned nodes and edges, so it shows in which aspect two graphs are similar
or different. The function is not positive semidefinite in general; during
training, hyperparameters that give a covariance matrix that is not positive
definite are discarded.

Experiments: molecular property prediction on ESOL, FreeSolv, Lipophilicity,
Photoswitch and a 2000-molecule subset of QM8 (6 properties), against GPs with
Tanimoto, subsequence string (SSK), Weisfeiler-Lehman and four other graph
kernels. The graph GOSPA GP is best in RMSE on ESOL, Lipophilicity and
Photoswitch, second on FreeSolv, and best among the graph-input kernels on QM8.

Settings in the paper: $c = 3$, $p = 2$, $p' = 1$; node attribute = atom type
with base metric $d(x, y) = 0$ if $x = y$ and $c$ otherwise; $\epsilon$ chosen
by the marginal likelihood on a grid over $[0, 3]$ with step 0.2; $\ell$ and
$\lambda$ fitted with Adam (learning rate 0.001, 2000 iterations, both
initialised at 1); 20 random 80/20 splits.

## Install

```bash
git clone https://github.com/JinhaoGu/GraphGOSPA-similarity
cd GraphGOSPA-similarity
pip install -e ".[torch]"        # or ".[gpytorch]", ".[gpflow]", ".[torch,gpytorch,gpflow,test]"
```

## Usage

The GP never solves an LP during training. You compute the distance matrix of
all molecules (training and test) once, and the GP inputs are row indices into
that matrix.

```python
import numpy as np
from graphgospa_gp import load_dataset, molecules_to_graphs, pairwise_distances
from graphgospa_gp.torch_gp import GraphGOSPAGP        # or .gpytorch_gp, .gpflow_gp

smiles, y = load_dataset("FreeSolv")                   # or your own SMILES and targets
graphs = molecules_to_graphs(smiles, c=3.0)            # atom type -> node attribute
D = pairwise_distances(graphs, c=3.0, p=2.0, epsilon=1.0, n_jobs=-1)
# on a GPU: pairwise_distances(graphs, c=3.0, p=2.0, epsilon=1.0, solver="pdhg")

idx = np.random.default_rng(0).permutation(len(y))
train, test = idx[:500], idx[500:]
gp = GraphGOSPAGP(D, power=1.0).fit(train, y[train])   # fits lambda, ell, noise, mean
mean, var = gp.predict(test)                           # predictive mean and variance of y
```

`GraphGOSPAGP` has the same interface in all three backends: `fit`,
`predict`, `nlpd`, `log_marginal_likelihood` and `hyperparameters`.

| Backend | Module | Needs | Optimiser |
|---|---|---|---|
| PyTorch | `graphgospa_gp.torch_gp` | `torch` | `torch.optim.LBFGS` (strong Wolfe), or Adam |
| GPyTorch | `graphgospa_gp.gpytorch_gp` | `torch`, `gpytorch` | SciPy L-BFGS-B, or Adam |
| GPflow | `graphgospa_gp.gpflow_gp` | `tensorflow`, `gpflow` | SciPy L-BFGS-B, or Adam |

The PyTorch backend writes the exact GP out with a Cholesky factorisation. The
GPyTorch and GPflow kernels (`GraphGOSPAKernel`) can be used in your own models.

To predict new molecules, compute the distances between the new and the training
molecules with `pairwise_distances(new_graphs, train_graphs, ...)`, or compute
one matrix over all molecules together.

### Solvers

Each pair of molecules is one small LP. There are two solvers:

- `solver="highs"` (default): the exact optimum with HiGHS (SciPy), one CPU
  process per core.
- `solver="pdhg"`: a batched first-order solver (PDHG) in PyTorch that solves
  thousands of pairs at once on a GPU (needs `torch`). It stops at a small
  certified gap (`tol`), so it is near-exact. Use it for more than about 1000
  molecules.

Compute each distance matrix once per value of $\epsilon$ and reuse it.

### Positive definiteness

$\exp(-d^{p'}/\ell)$ is positive semidefinite for every $\ell$ when $d^{p'}$
is of negative type (Schoenberg). `negative_type_violation(D)` checks a
distance matrix (0 means negative type). If a fit's covariance matrix
is not positive definite, `fit` raises `NotPositiveDefiniteError`. Predictive
variances below the noise variance are raised to it, with a warning.

### Benchmark script

```bash
python scripts/run_regression.py --dataset FreeSolv --backend torch \
    --epsilon $(seq 0.2 0.2 3.0) --n-splits 20
```

It follows the paper: 20 random 80/20 splits and a grid of $\epsilon$. For each split it fits one GP per value of
$\epsilon$ and keeps the one with the highest training log marginal likelihood.
Distance matrices are cached in `cache/`, so later runs (for example with the
other backend) skip the LPs. Add `--solver pdhg` to compute them on a GPU.
Datasets: `ESOL`, `FreeSolv`, `Lipophilicity`,
`Photoswitch` (in `graphgospa_gp/data/`).
Values of $\epsilon$ that fail the negative-type check are skipped
(`--allow-indefinite` keeps them).

Results, solver timings and implementation details:
[`docs/RESULTS.md`](docs/RESULTS.md).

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

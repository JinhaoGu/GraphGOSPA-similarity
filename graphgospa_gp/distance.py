"""Graph GOSPA distances between graphs, computed in parallel and cached on disk."""

from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linprog

from . import graph_gospa_lp as _gg


def graph_gospa(g1, g2, c, p, epsilon, method="highs-ipm"):
    """LP graph GOSPA distance between two graphs given as (attributes, adjacency).

    method: SciPy HiGHS method for the LP ("highs-ipm", "highs-ds" or "highs").
    All give the same optimum. On molecules the interior point method is as
    fast as dual simplex for small graphs and faster above about 25 atoms.
    """
    def solve(f, A_eq, b_eq):
        res = linprog(f, A_eq=A_eq, b_eq=b_eq, method=method)
        if not res.success:
            raise RuntimeError(f"LP solver failed: {res.message}")
        return res.x, res.fun

    (attr1, adj1), (attr2, adj2) = g1, g2
    return _gg._graph_GOSPA(attr1, attr2, adj1, adj2, c, p, epsilon, False, solve)[0]


def _distances(pairs, c, p, epsilon, method):
    return [graph_gospa(g1, g2, c, p, epsilon, method) for g1, g2 in pairs]


def pairwise_distances(graphs, graphs2=None, *, c, p, epsilon, method="highs-ipm",
                       n_jobs=-1, verbose=0):
    """Matrix of graph GOSPA distances.

    With graphs2=None the result is the symmetric len(graphs) x len(graphs)
    matrix; only the upper triangle is solved. Otherwise it is
    len(graphs) x len(graphs2). n_jobs follows joblib (-1 = all cores).
    """
    if graphs2 is None:
        rows, cols = np.triu_indices(len(graphs), k=1)
        shape = (len(graphs), len(graphs))
    else:
        rows, cols = (a.ravel() for a in np.indices((len(graphs), len(graphs2))))
        shape = (len(graphs), len(graphs2))
    other = graphs if graphs2 is None else graphs2

    # A few hundred tasks: enough for load balancing, few enough that the
    # cost of sending graphs to the workers stays small.
    n_tasks = max(1, min(len(rows), 512))
    chunks = np.array_split(np.arange(len(rows)), n_tasks)
    results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_distances)([(graphs[rows[k]], other[cols[k]]) for k in chunk],
                            c, p, epsilon, method)
        for chunk in chunks)

    D = np.zeros(shape)
    D[rows, cols] = np.concatenate([np.asarray(r, dtype=float) for r in results])
    if graphs2 is None:
        D += D.T
    return D


def cached_pairwise_distances(path, graphs, **kwargs):
    """pairwise_distances(graphs, **kwargs), saved to and loaded from the .npy file `path`."""
    path = Path(path)
    if path.exists():
        D = np.load(path)
        if D.shape != (len(graphs), len(graphs)):
            raise ValueError(f"{path} has shape {D.shape}, expected {(len(graphs),) * 2}")
        return D
    D = pairwise_distances(graphs, **kwargs)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, D)
    return D


def negative_type_violation(D):
    """How far the distance matrix D is from being of negative type.

    Returns the share of negative eigenvalue mass of -J D J / 2, where J is
    the centring matrix. 0 means D is of negative type on these points, and
    then exp(-D / lengthscale) is positive semidefinite for every lengthscale
    (Schoenberg's theorem). Pass D**p' to check the kernel with power p'.
    """
    D = np.asarray(D, dtype=np.float64)
    J = np.eye(len(D)) - 1.0 / len(D)
    ev = np.linalg.eigvalsh(-0.5 * J @ D @ J)
    total = np.abs(ev).sum()
    return float(-ev[ev < 0].sum() / total) if total > 0 else 0.0

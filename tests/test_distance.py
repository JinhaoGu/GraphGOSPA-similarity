import numpy as np
import pytest

from graphgospa_gp import graph_gospa, load_dataset, molecules_to_graphs, pairwise_distances
from graphgospa_gp.graph_gospa_lp import LP_graph_GOSPA  # HiGHS interior point

C, P, EPS = 3.0, 2.0, 1.0


def test_closed_form_values():
    g = dict(zip(["C", "N", "CC"], molecules_to_graphs(["C", "N", "CC"], c=C)))
    assert graph_gospa(g["C"], g["C"], C, P, EPS) == pytest.approx(0.0, abs=1e-9)
    # different atom types: node cost c^p
    assert graph_gospa(g["C"], g["N"], C, P, EPS) == pytest.approx(C)
    # one missed node (c^p/2) plus half an edge mismatch (eps^p/2)
    assert graph_gospa(g["C"], g["CC"], C, P, EPS) ** P == pytest.approx(C ** P / 2 + EPS ** P / 2)


def test_solvers_agree_and_matrix_is_symmetric():
    smiles, _ = load_dataset("FreeSolv")
    graphs = molecules_to_graphs(smiles[:12], c=C)
    D = pairwise_distances(graphs, c=C, p=P, epsilon=EPS, n_jobs=2)
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)
    for i, j in [(0, 1), (3, 7), (5, 11)]:
        attr1, adj1 = graphs[i]
        attr2, adj2 = graphs[j]
        assert D[i, j] == pytest.approx(LP_graph_GOSPA(attr1, attr2, adj1, adj2, C, P, EPS)[0],
                                        rel=1e-6, abs=1e-8)


def test_cross_distances():
    smiles, _ = load_dataset("ESOL")
    a = molecules_to_graphs(smiles[:6], c=C)
    full = pairwise_distances(a, c=C, p=P, epsilon=EPS, n_jobs=1)
    cross = pairwise_distances(a[:2], a[2:], c=C, p=P, epsilon=EPS, n_jobs=1)
    assert np.allclose(cross, full[:2, 2:])


def test_negative_type_violation():
    from graphgospa_gp import negative_type_violation
    x = np.random.default_rng(0).normal(size=(30, 1))
    gap = np.abs(x - x.T)
    # |x - y|^a on the line is of negative type exactly when a <= 2
    assert negative_type_violation(gap) < 1e-10
    assert negative_type_violation(gap ** 2) < 1e-10
    assert negative_type_violation(gap ** 4) > 1e-3


def test_pdhg_matches_highs():
    """The batched solver (run on the CPU here) gives an upper bound within tol."""
    pytest.importorskip("torch")
    smiles, _ = load_dataset("FreeSolv")
    graphs = molecules_to_graphs(smiles[:16], c=C)
    exact = pairwise_distances(graphs, c=C, p=P, epsilon=EPS, n_jobs=2)
    tol = 1e-4
    approx = pairwise_distances(graphs, c=C, p=P, epsilon=EPS, solver="pdhg", tol=tol,
                                device="cpu")
    assert np.allclose(approx, approx.T) and np.allclose(np.diag(approx), 0)
    iu = np.triu_indices(len(graphs), 1)
    a, e = approx[iu] ** P, exact[iu] ** P   # the gap is on the p-th power
    assert np.all(a >= e - 1e-4 * np.maximum(e, 1))     # float32: allow a little below
    assert np.all(a <= e * (1 + 2 * tol) + 1e-5)
    cross = pairwise_distances(graphs[:3], graphs[3:], c=C, p=P, epsilon=EPS, solver="pdhg",
                               tol=tol, device="cpu")
    assert np.allclose(cross, approx[:3, 3:], rtol=2 * tol)

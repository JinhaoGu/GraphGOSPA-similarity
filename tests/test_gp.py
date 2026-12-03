import warnings

import numpy as np
import pytest


def _toy_problem(n=40, seed=0):
    # A random metric (Euclidean distances between points) and a smooth target
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n, 3))
    D = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    y = np.sin(pts[:, 0]) + 0.1 * rng.normal(size=n)
    return D, y


def _set_and_lml(backend, D, train, y, theta):
    """Log marginal likelihood at fixed hyperparameters theta."""
    variance, lengthscale, noise, mean = theta
    if backend == "gpflow":
        from graphgospa_gp.gpflow_gp import GraphGOSPAGP
        gp = GraphGOSPAGP(D, optimizer="adam", steps=0).fit(train, y[train])
        gp.model.kernel.variance.assign(variance)
        gp.model.kernel.lengthscale.assign(lengthscale)
        gp.model.likelihood.variance.assign(noise)
        gp.model.mean_function.c.assign([mean])
    elif backend == "torch":
        import torch
        from graphgospa_gp.base import NOISE_FLOOR
        from graphgospa_gp.torch_gp import GraphGOSPAGP, _inverse_softplus
        gp = GraphGOSPAGP(D, optimizer="adam", steps=0).fit(train, y[train])
        with torch.no_grad():
            gp.raw.copy_(torch.tensor([_inverse_softplus(variance), _inverse_softplus(lengthscale),
                                       _inverse_softplus(noise - NOISE_FLOOR), mean]))
        gp._cache_posterior()
    else:
        from graphgospa_gp.gpytorch_gp import GraphGOSPAGP
        gp = GraphGOSPAGP(D, optimizer="adam", steps=0).fit(train, y[train])
        gp.model.covar_module.outputscale = variance
        gp.model.covar_module.base_kernel.lengthscale = lengthscale
        gp.likelihood.noise = noise
        gp.model.mean_module.constant.data.fill_(mean)
    return gp


@pytest.mark.parametrize("other", ["gpytorch", "torch"])
@pytest.mark.parametrize("theta", [(1.0, 1.0, 0.1, 0.0), (2.0, 0.5, 0.3, 0.2)])
def test_backends_agree_at_fixed_hyperparameters(theta, other):
    pytest.importorskip("gpflow")
    pytest.importorskip("gpytorch" if other == "gpytorch" else "torch")
    D, y = _toy_problem()
    train, test = np.arange(30), np.arange(30, 40)
    a = _set_and_lml("gpflow", D, train, y, theta)
    b = _set_and_lml(other, D, train, y, theta)
    assert a.log_marginal_likelihood() == pytest.approx(b.log_marginal_likelihood(), rel=1e-6)
    ma, va = a.predict(test)
    mb, vb = b.predict(test)
    assert np.allclose(ma, mb, rtol=1e-6) and np.allclose(va, vb, rtol=1e-6)


def test_torch_optimisers_reach_the_scipy_optimum():
    pytest.importorskip("gpytorch")
    from graphgospa_gp.gpytorch_gp import GraphGOSPAGP as Reference
    from graphgospa_gp.torch_gp import GraphGOSPAGP
    D, y = _toy_problem()
    train = np.arange(30)
    ref = Reference(D).fit(train, y[train]).log_marginal_likelihood()
    assert GraphGOSPAGP(D).fit(train, y[train]).log_marginal_likelihood() == pytest.approx(ref, abs=1e-3)
    adam = GraphGOSPAGP(D, optimizer="adam", lr=0.05, steps=3000).fit(train, y[train])
    assert adam.log_marginal_likelihood() == pytest.approx(ref, abs=0.05)


@pytest.mark.parametrize("backend", ["gpflow", "gpytorch", "torch"])
def test_indefinite_similarity_raises_or_fits(backend):
    """With an indefinite similarity, fit either raises NotPositiveDefiniteError or returns a
    model whose predictive variances are clipped to the noise variance (never negative)."""
    pytest.importorskip(backend)
    from graphgospa_gp import NotPositiveDefiniteError
    if backend == "gpflow":
        from graphgospa_gp.gpflow_gp import GraphGOSPAGP
    elif backend == "gpytorch":
        from graphgospa_gp.gpytorch_gp import GraphGOSPAGP
    else:
        from graphgospa_gp.torch_gp import GraphGOSPAGP
    x = np.random.default_rng(1).normal(size=40)
    D = np.abs(x[:, None] - x[None]) ** 4  # not of negative type
    y = np.sin(3 * x)
    try:
        gp = GraphGOSPAGP(D).fit(np.arange(30), y[:30])
    except NotPositiveDefiniteError:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _, var = gp.predict(np.arange(30, 40))
    assert np.all(var > 0)


@pytest.mark.parametrize("backend", ["gpflow", "gpytorch", "torch"])
def test_training_improves_fit(backend):
    pytest.importorskip(backend)
    if backend == "gpflow":
        from graphgospa_gp.gpflow_gp import GraphGOSPAGP
    elif backend == "gpytorch":
        from graphgospa_gp.gpytorch_gp import GraphGOSPAGP
    else:
        from graphgospa_gp.torch_gp import GraphGOSPAGP
    D, y = _toy_problem()
    train, test = np.arange(30), np.arange(30, 40)
    untrained = GraphGOSPAGP(D, optimizer="adam", steps=0).fit(train, y[train])
    trained = GraphGOSPAGP(D).fit(train, y[train])
    assert trained.log_marginal_likelihood() > untrained.log_marginal_likelihood()
    mean, var = trained.predict(test)
    assert np.all(var > 0)
    assert np.sqrt(np.mean((mean - y[test]) ** 2)) < np.std(y[test]) * 1.5

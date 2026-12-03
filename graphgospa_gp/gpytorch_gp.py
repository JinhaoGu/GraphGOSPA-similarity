"""GPyTorch backend of the graph GOSPA GP."""

import gpytorch
import numpy as np
import torch
from linear_operator.utils.errors import NotPSDError
from scipy.optimize import minimize

from .base import NOISE_FLOOR, GraphGOSPAGPBase

# Always use exact Cholesky solves. GPyTorch switches to conjugate gradients
# above 800 points by default, which changes the results slightly.
_EXACT = int(1e7)


class GraphGOSPAKernel(gpytorch.kernels.Kernel):
    """k(i, j) = exp(-distances_pow[i, j] / lengthscale).

    Wrap it in gpytorch.kernels.ScaleKernel for the variance. Inputs are
    N x 1 tensors of indices into distances_pow, the matrix of graph GOSPA
    distances raised to the power p'.
    """

    has_lengthscale = True

    def __init__(self, distances_pow, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("distances_pow",
                             torch.as_tensor(distances_pow, dtype=torch.float64))

    def forward(self, x1, x2, diag=False, **params):
        i = x1[..., 0].round().long()
        j = x2[..., 0].round().long()
        if diag:
            return torch.exp(-self.distances_pow[i, j] / self.lengthscale[..., 0])
        d = self.distances_pow[i.unsqueeze(-1), j.unsqueeze(-2)]
        return torch.exp(-d / self.lengthscale)


class _ExactGP(gpytorch.models.ExactGP):
    def __init__(self, x, y, likelihood, distances_pow):
        super().__init__(x, y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(GraphGOSPAKernel(distances_pow))

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x),
                                                         self.covar_module(x))


class GraphGOSPAGP(GraphGOSPAGPBase):
    __doc__ = GraphGOSPAGPBase.__doc__

    def _fit(self, idx, y_scaled, lengthscale):
        self.x = torch.as_tensor(idx, dtype=torch.float64)[:, None]
        self.y = torch.as_tensor(y_scaled, dtype=torch.float64)
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood(
            noise_constraint=gpytorch.constraints.GreaterThan(NOISE_FLOOR)).double()
        self.model = _ExactGP(self.x, self.y, self.likelihood, self.distances_pow).double()
        self.model.covar_module.outputscale = 1.0
        self.model.covar_module.base_kernel.lengthscale = lengthscale
        self.likelihood.noise = 1.0

        self.model.train()
        self.likelihood.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)
        params = list(self.model.parameters())  # includes the likelihood noise
        with gpytorch.settings.max_cholesky_size(_EXACT):
            if self.optimizer == "lbfgs":
                self._fit_lbfgs(mll, params)
            else:
                opt = torch.optim.Adam(params, lr=self.lr)
                for _ in range(self.steps):
                    opt.zero_grad()
                    loss = -mll(self.model(self.x), self.y)
                    loss.backward()
                    opt.step()

    def _fit_lbfgs(self, mll, params):
        """SciPy L-BFGS-B on the raw parameters, the optimiser GPflow uses.

        Hyperparameters whose covariance matrix is not positive definite
        give an infinite loss, so the line search steps back from them.
        """
        to_vector = torch.nn.utils.parameters_to_vector
        from_vector = torch.nn.utils.vector_to_parameters
        best = {"loss": np.inf, "theta": to_vector(params).detach().clone()}

        def loss_and_grad(theta):
            from_vector(torch.as_tensor(theta, dtype=torch.float64), params)
            self.model.zero_grad()
            try:
                # GPyTorch divides by the number of points; GPflow does not
                loss = -mll(self.model(self.x), self.y) * len(self.y)
            except NotPSDError:
                return np.inf, np.zeros_like(theta)
            loss.backward()
            value = float(loss)
            if value < best["loss"]:
                best.update(loss=value, theta=torch.as_tensor(theta).clone())
            return value, to_vector([p.grad for p in params]).numpy().copy()

        x0 = to_vector(params).detach().numpy().copy()
        minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=1000))
        from_vector(best["theta"], params)

    def _predict(self, idx):
        self.model.eval()
        self.likelihood.eval()
        x = torch.as_tensor(idx, dtype=torch.float64)[:, None]
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(_EXACT):
            pred = self.likelihood(self.model(x))
            return pred.mean.numpy(), pred.variance.numpy()

    def log_marginal_likelihood(self):
        self.model.train()
        self.likelihood.train()
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)
        with torch.no_grad(), gpytorch.settings.max_cholesky_size(_EXACT):
            # GPyTorch divides the log marginal likelihood by the number of points
            return float(mll(self.model(self.x), self.y)) * len(self.y)

    def hyperparameters(self):
        m = self.model
        with torch.no_grad():
            return {"variance": m.covar_module.outputscale.item(),
                    "lengthscale": m.covar_module.base_kernel.lengthscale.item(),
                    "noise": self.likelihood.noise.item(),
                    "mean": m.mean_module.constant.item()}

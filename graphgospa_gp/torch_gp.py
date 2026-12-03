"""Plain PyTorch backend of the graph GOSPA GP (no GPyTorch).

The exact GP is written out with a Cholesky factorisation and trained with
torch.optim: L-BFGS with a strong Wolfe line search (default) or Adam.
"""

import math

import torch
import torch.nn.functional as F

from .base import NOISE_FLOOR, GraphGOSPAGPBase

# Loss returned for hyperparameters whose covariance matrix is not positive
# definite. It is finite, so the line search can step back from it.
_FAILED_LOSS = 1e10


def _inverse_softplus(x):
    return x + math.log(-math.expm1(-x))


class GraphGOSPAGP(GraphGOSPAGPBase):
    __doc__ = GraphGOSPAGPBase.__doc__

    # The same parametrisation as the GPflow and GPyTorch backends:
    # variance = softplus(r0), lengthscale = softplus(r1),
    # noise = NOISE_FLOOR + softplus(r2), mean = r3.
    def _unpack(self):
        r = self.raw
        return F.softplus(r[0]), F.softplus(r[1]), NOISE_FLOOR + F.softplus(r[2]), r[3]

    def _negative_lml(self):
        """Negative log marginal likelihood, or None if the matrix is not positive definite."""
        variance, lengthscale, noise, mean = self._unpack()
        n = len(self.y)
        K = variance * torch.exp(-self.d_train / lengthscale)
        K = K + noise * torch.eye(n, dtype=K.dtype)
        L, info = torch.linalg.cholesky_ex(K)
        if info.item() != 0:
            return None
        r = (self.y - mean)[:, None]
        alpha = torch.cholesky_solve(r, L)
        return (0.5 * (r * alpha).sum() + torch.log(torch.diagonal(L)).sum()
                + 0.5 * n * math.log(2 * math.pi))

    def _fit(self, idx, y_scaled, lengthscale):
        D = torch.as_tensor(self.distances_pow)
        self.train_idx = torch.as_tensor(idx)
        self.d_train = D[self.train_idx][:, self.train_idx]
        self.y = torch.as_tensor(y_scaled, dtype=torch.float64)
        self.raw = torch.tensor([_inverse_softplus(1.0), _inverse_softplus(lengthscale),
                                 _inverse_softplus(1.0 - NOISE_FLOOR), 0.0],
                                dtype=torch.float64, requires_grad=True)
        best = {"loss": math.inf, "raw": self.raw.detach().clone()}

        def closure():
            opt.zero_grad()
            loss = self._negative_lml()
            if loss is None:
                self.raw.grad = torch.zeros_like(self.raw)
                return torch.tensor(_FAILED_LOSS, dtype=torch.float64)
            loss.backward()
            if loss.item() < best["loss"]:
                best.update(loss=loss.item(), raw=self.raw.detach().clone())
            return loss

        if self.optimizer == "lbfgs":
            opt = torch.optim.LBFGS([self.raw], lr=1.0, max_iter=1000,
                                    tolerance_grad=1e-7, tolerance_change=1e-12,
                                    line_search_fn="strong_wolfe")
            opt.step(closure)
        else:
            opt = torch.optim.Adam([self.raw], lr=self.lr)
            for _ in range(self.steps):
                opt.step(closure)
        with torch.no_grad():
            self.raw.copy_(best["raw"])
        self._cache_posterior()

    def _cache_posterior(self):
        with torch.no_grad():
            variance, lengthscale, noise, mean = self._unpack()
            n = len(self.y)
            K = variance * torch.exp(-self.d_train / lengthscale) + noise * torch.eye(n, dtype=torch.float64)
            L, info = torch.linalg.cholesky_ex(K)
            self._L = L if info.item() == 0 else None
            if self._L is not None:
                self._alpha = torch.cholesky_solve((self.y - mean)[:, None], L)

    def _predict(self, idx):
        if self._L is None:
            raise RuntimeError("the fitted covariance matrix is not positive definite")
        with torch.no_grad():
            variance, lengthscale, noise, mean = self._unpack()
            D = torch.as_tensor(self.distances_pow)
            k_star = variance * torch.exp(-D[torch.as_tensor(idx)][:, self.train_idx] / lengthscale)
            mu = mean + (k_star @ self._alpha).squeeze(-1)
            v = torch.linalg.solve_triangular(self._L, k_star.T, upper=False)
            var = variance - (v * v).sum(0) + noise
        return mu.numpy(), var.numpy()

    def log_marginal_likelihood(self):
        with torch.no_grad():
            loss = self._negative_lml()
        return -math.inf if loss is None else -float(loss)

    def hyperparameters(self):
        with torch.no_grad():
            variance, lengthscale, noise, mean = (v.item() for v in self._unpack())
        return {"variance": variance, "lengthscale": lengthscale, "noise": noise, "mean": mean}

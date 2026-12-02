"""Backend-independent part of the graph GOSPA GP: target scaling and initial values."""

import warnings

import numpy as np

NOISE_FLOOR = 1e-4  # lower bound of the noise variance (standardised targets)


class NotPositiveDefiniteError(RuntimeError):
    """The fitted covariance matrix is not positive definite.

    The graph GOSPA similarity is not always a valid kernel. When this is
    raised, discard the model (for example, try another epsilon).
    """


class GraphGOSPAGPBase:
    """GP regression with the graph GOSPA similarity

        k(X, Y) = variance * exp(-d(X, Y)**power / lengthscale),

    where d is the graph GOSPA distance. The inputs of the GP are integer
    indices into a precomputed distance matrix `distances` (see
    graphgospa_gp.distance), so no LP is solved during training or prediction.

    The targets are standardised with the training mean and standard
    deviation. predict() returns values in the original units.

    variance and lengthscale are fitted by maximising the log marginal
    likelihood, together with a constant mean and the noise variance.
    The lengthscale starts at the median of d**power over the training pairs,
    so that the kernel matrix starts neither diagonal nor constant.
    """

    def __init__(self, distances, power=1.0, optimizer="lbfgs", lr=0.01, steps=2000):
        if optimizer not in ("lbfgs", "adam"):
            raise ValueError("optimizer must be 'lbfgs' or 'adam'")
        D = np.asarray(distances, dtype=np.float64)
        if D.ndim != 2 or D.shape[0] != D.shape[1]:
            raise ValueError("distances must be a square matrix")
        self.distances_pow = D ** power
        self.power = power
        self.optimizer = optimizer
        self.lr = lr
        self.steps = steps

    def _initial_lengthscale(self, idx):
        sub = self.distances_pow[np.ix_(idx, idx)]
        off_diagonal = sub[~np.eye(len(idx), dtype=bool)]
        positive = off_diagonal[off_diagonal > 0]
        return float(np.median(positive)) if positive.size else 1.0

    def fit(self, train_idx, y):
        idx = np.asarray(train_idx, dtype=np.int64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.y_mean, self.y_std = y.mean(), y.std()
        if not self.y_std > 0:
            self.y_std = 1.0
        self._fit(idx, (y - self.y_mean) / self.y_std, self._initial_lengthscale(idx))
        try:
            lml = self.log_marginal_likelihood()
        except Exception as exc:  # backend-specific Cholesky errors
            raise NotPositiveDefiniteError(str(exc)) from exc
        if not np.isfinite(lml):
            raise NotPositiveDefiniteError("log marginal likelihood is not finite")
        return self

    def predict(self, test_idx):
        """Predictive mean and variance of y (noise included), in the original units.

        If the similarity matrix over training and test molecules is not
        positive semidefinite, a predictive variance can come out below the
        noise variance or even negative. Such variances are raised to the
        noise variance, with a warning.
        """
        mean, var = self._predict_checked(test_idx)
        return mean * self.y_std + self.y_mean, var * self.y_std ** 2

    def _predict_checked(self, test_idx):
        mean, var = self._predict(np.asarray(test_idx, dtype=np.int64))
        noise = self.hyperparameters()["noise"]
        low = var < noise
        if low.any():
            warnings.warn(f"{low.sum()} predictive variances below the noise variance "
                          "(the similarity matrix is not positive semidefinite); "
                          "they are set to the noise variance", RuntimeWarning, stacklevel=3)
            var = np.where(low, noise, var)
        return mean, var

    def nlpd(self, test_idx, y):
        """Mean negative log predictive density of y, on the standardised scale."""
        mean, var = self._predict_checked(test_idx)
        z = (np.asarray(y, dtype=np.float64).ravel() - self.y_mean) / self.y_std
        return float(np.mean(0.5 * np.log(2 * np.pi * var) + 0.5 * (z - mean) ** 2 / var))

    # Implemented by the backends; all values are on the standardised scale.
    def _fit(self, idx, y_scaled, lengthscale):
        raise NotImplementedError

    def _predict(self, idx):
        raise NotImplementedError

    def log_marginal_likelihood(self):
        """Log marginal likelihood of the standardised training targets."""
        raise NotImplementedError

    def hyperparameters(self):
        raise NotImplementedError
